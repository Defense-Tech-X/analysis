from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from flightlog.record import Segment
from vertical.model import VerticalParams, regressors, trajectory

TAU_GRID_S = tuple(round(0.05 * k, 2) for k in range(11))
KV_BOUNDS = (0.02, 5.0)
KV_SEARCH = np.geomspace(*KV_BOUNDS, 25)


@dataclass(frozen=True)
class TauPoint:
    tau_s: float
    rms_px: float
    params: VerticalParams


@dataclass(frozen=True)
class VerticalFit:
    """Output-error fit of the height over all segments, best over the tau grid.

    Names in `free` were estimated; the other model values were held fixed.
    Every segment gets its own initial height and speed. `stderr` is the formal
    1-sigma error from the Jacobian at the best tau.
    """

    free: tuple[str, ...]
    params: VerticalParams
    stderr: dict[str, float]
    ku_kv_corr: float
    rms_px: float
    initial_states: np.ndarray
    tau_profile: list[TauPoint]


def fit_free(segments: list[Segment]) -> VerticalFit:
    return _fit_over_tau(segments, ("ku", "kv", "u_eq"), held={})


def fit_with_u_eq(segments: list[Segment], u_eq: float) -> VerticalFit:
    return _fit_over_tau(segments, ("ku", "kv"), held={"u_eq": u_eq})


def fit_initial_states(segments: list[Segment], params: VerticalParams) -> VerticalFit:
    return _fit_over_tau(segments, (), held={"ku": params.ku, "kv": params.kv, "u_eq": params.u_eq})


def _fit_over_tau(segments: list[Segment], free: tuple[str, ...], held: dict) -> VerticalFit:
    samples = sum(len(segment.height_px) for segment in segments)
    profile, states = [], []
    for tau_s in TAU_GRID_S:
        params, initial_states, rss = _fit_at_tau(segments, held, tau_s)
        profile.append(TauPoint(tau_s, float(np.sqrt(rss / samples)), params))
        states.append(initial_states)

    best = int(np.argmin([point.rms_px for point in profile]))
    params = profile[best].params
    stderr, ku_kv_corr = _formal_errors(segments, free, params, states[best])
    return VerticalFit(free, params, stderr, ku_kv_corr, profile[best].rms_px, states[best], profile)


def _fit_at_tau(segments: list[Segment], held: dict, tau_s: float):
    if "kv" in held:
        kv = held["kv"]
    else:
        kv = _best_kv(lambda candidate: _project(segments, candidate, tau_s, held)[2])
    gains, initial_states, rss = _project(segments, kv, tau_s, held)
    ku, u_eq = _unpack_gains(gains, held)
    return VerticalParams(ku, kv, u_eq, tau_s), initial_states, rss


def _project(segments: list[Segment], kv: float, tau_s: float, held: dict):
    """Exact least squares over the parameters that are linear for fixed kv and tau."""
    gain_blocks, state_blocks, targets = [], [], []
    for segment in segments:
        height = regressors(segment, kv, tau_s)[0]
        target = segment.height_px
        if "ku" in held:
            target = target - held["ku"] * (height[:, 2] + held["u_eq"] * height[:, 3])
            gain = height[:, :0]
        elif "u_eq" in held:
            gain = height[:, 2:3] + held["u_eq"] * height[:, 3:4]
        else:
            gain = height[:, 2:4]
        gain_blocks.append(gain)
        state_blocks.append(height[:, :2])
        targets.append(target)

    design = _stack_design(gain_blocks, state_blocks)
    target = np.concatenate(targets)
    scale = np.linalg.norm(design, axis=0)
    solution = np.linalg.lstsq(design / scale, target, rcond=None)[0] / scale
    rss = float(np.sum((design @ solution - target) ** 2))
    n_gains = gain_blocks[0].shape[1]
    return solution[:n_gains], solution[n_gains:].reshape(-1, 2), rss


def _stack_design(gain_blocks: list[np.ndarray], state_blocks: list[np.ndarray]) -> np.ndarray:
    """Shared throttle gains in the first columns, one (h0, v0) column pair per segment."""
    n_gains = gain_blocks[0].shape[1]
    rows = sum(len(block) for block in state_blocks)
    design = np.zeros((rows, n_gains + 2 * len(state_blocks)))
    row = 0
    for k, (gain, state) in enumerate(zip(gain_blocks, state_blocks)):
        stop = row + len(state)
        design[row:stop, :n_gains] = gain
        design[row:stop, n_gains + 2 * k:n_gains + 2 * k + 2] = state
        row = stop
    return design


def _unpack_gains(gains: np.ndarray, held: dict) -> tuple[float, float]:
    if "ku" in held:
        return held["ku"], held["u_eq"]
    if "u_eq" in held:
        return float(gains[0]), held["u_eq"]
    return float(gains[0]), float(gains[1] / gains[0])


def _best_kv(rss_of) -> float:
    """Coarse log grid, then bounded refinement between the neighbours of the best node."""
    values = [rss_of(kv) for kv in KV_SEARCH]
    best = int(np.argmin(values))
    low = KV_SEARCH[max(best - 1, 0)]
    high = KV_SEARCH[min(best + 1, len(KV_SEARCH) - 1)]
    return float(minimize_scalar(rss_of, bounds=(low, high), method="bounded", options={"xatol": 1e-4}).x)


def _formal_errors(segments, free, params: VerticalParams, initial_states: np.ndarray) -> tuple[dict, float]:
    if not free:
        return {}, float("nan")

    base = {"ku": params.ku, "kv": params.kv, "u_eq": params.u_eq}

    def residuals(x: np.ndarray) -> np.ndarray:
        values = dict(base, **dict(zip(free, x)))
        trial = VerticalParams(values["ku"], values["kv"], values["u_eq"], params.tau_s)
        states = x[len(free):].reshape(-1, 2)
        return np.concatenate([
            trajectory(segment, trial, h0, v0)[0] - segment.height_px
            for segment, (h0, v0) in zip(segments, states)
        ])

    x0 = np.concatenate([[base[name] for name in free], initial_states.ravel()])
    jacobian = _central_jacobian(residuals, x0)
    residual = residuals(x0)
    dof = max(len(residual) - len(x0), 1)
    covariance = np.linalg.pinv(jacobian.T @ jacobian) * float(residual @ residual) / dof
    stderr = np.sqrt(np.diag(covariance))

    ku_kv_corr = float("nan")
    if "ku" in free and "kv" in free:
        i, j = free.index("ku"), free.index("kv")
        ku_kv_corr = float(covariance[i, j] / (stderr[i] * stderr[j]))
    return {name: float(stderr[k]) for k, name in enumerate(free)}, ku_kv_corr


def _central_jacobian(function, x0: np.ndarray, relative_step: float = 1e-6) -> np.ndarray:
    steps = relative_step * np.maximum(np.abs(x0), 1e-2)
    columns = []
    for k, step in enumerate(steps):
        shift = np.zeros_like(x0)
        shift[k] = step
        columns.append((function(x0 + shift) - function(x0 - shift)) / (2 * step))
    return np.column_stack(columns)
