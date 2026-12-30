"""One vertical model fitted over windows of many flights at once (output error of the height).

For fixed kv and tau the height is linear in each window's own (h0, v0) and in the shared gains
(ku, ku*(u_eq - U_REF), ku*drift). Each window's states are projected out once per grid point and
the rest is kept as 3x3 normal equations, so any subset of windows (one regime, all flights but
one) is fitted by summing them. Without drift the fit keeps the first two gains.

Two ways to build the normal equations: windows (each window gets its own best h0, v0, the
classic output-error fit), or forecasts (the state comes from the history before a start, the
error is the forecast after it, so the model is fitted for what it is used for).
"""
from dataclasses import dataclass

import numpy as np

from flightlog.record import Segment
from vertical.grid_model import U_REF, ModelParams, delayed_throttle, grid_index, responses

KV_GRID = np.geomspace(0.05, 3.0, 36)
TAU_GRID_S = np.round(np.arange(0.0, 0.55, 0.05), 2)
NEAR_BEST = 1.05


@dataclass(frozen=True)
class WindowStats:
    flight: str
    regime: str
    samples: int
    gram: np.ndarray
    cross: np.ndarray
    energy: np.ndarray


@dataclass(frozen=True)
class PooledFit:
    params: ModelParams
    rms_px: float
    windows: int
    samples: int
    # Ranges over the (kv, tau) grid points whose rms is within NEAR_BEST of the best.
    kv_range: tuple[float, float]
    tau_range_s: tuple[float, float]


def window_stats(segment: Segment, flight: str, regime: str) -> WindowStats:
    times = segment.time_s
    index = grid_index(times, times[0])
    gram = np.zeros((len(KV_GRID), len(TAU_GRID_S), 3, 3))
    cross = np.zeros((len(KV_GRID), len(TAU_GRID_S), 3))
    energy = np.zeros((len(KV_GRID), len(TAU_GRID_S)))
    for j, tau_s in enumerate(TAU_GRID_S):
        throttle = delayed_throttle(segment.record, times[0], int(index[-1]), tau_s)
        for i, kv in enumerate(KV_GRID):
            height = responses(throttle, kv, times[0]).height[index]
            basis, _ = np.linalg.qr(height[:, :2])
            gains = height[:, 2:] - basis @ (basis.T @ height[:, 2:])
            target = segment.height_px - basis @ (basis.T @ segment.height_px)
            gram[i, j] = gains.T @ gains
            cross[i, j] = gains.T @ target
            energy[i, j] = target @ target
    return WindowStats(flight, regime, len(times), gram, cross, energy)


def forecast_stats(segment: Segment, flight: str, regime_of, history_s: float, horizon_s: float,
                   every_s: float) -> list[WindowStats]:
    """One entry per forecast start: forecast errors over (start, start + horizon_s]."""
    times, heights = segment.time_s, segment.height_px
    stats, next_start = [], times[0] + history_s
    for start in range(len(times)):
        if times[start] < next_start:
            continue
        next_start = times[start] + every_s
        first = int(np.searchsorted(times, times[start] - history_s))
        end = int(np.searchsorted(times, times[start] + horizon_s, side="right"))
        if end - start < 2:
            continue
        stats.append(_forecast_entry(segment, first, start, end, flight, regime_of(heights[start:end], times[start:end])))
    return stats


def _forecast_entry(segment: Segment, first: int, start: int, end: int, flight: str, regime: str) -> WindowStats:
    times, heights = segment.time_s, segment.height_px
    index = grid_index(times[first:end], times[first])
    split = start + 1 - first
    gram = np.zeros((len(KV_GRID), len(TAU_GRID_S), 3, 3))
    cross = np.zeros((len(KV_GRID), len(TAU_GRID_S), 3))
    energy = np.zeros((len(KV_GRID), len(TAU_GRID_S)))
    past, future = heights[first:start + 1], heights[start + 1:end]
    for j, tau_s in enumerate(TAU_GRID_S):
        throttle = delayed_throttle(segment.record, times[first], int(index[-1]), tau_s)
        for i, kv in enumerate(KV_GRID):
            height = responses(throttle, kv, times[first]).height[index]
            from_past = height[split:, :2] @ np.linalg.pinv(height[:split, :2])
            design = height[split:, 2:] - from_past @ height[:split, 2:]
            target = future - from_past @ past
            gram[i, j] = design.T @ design
            cross[i, j] = design.T @ target
            energy[i, j] = target @ target
    return WindowStats(flight, regime, end - start - 1, gram, cross, energy)


def fit(windows: list[WindowStats], drift: bool = True) -> PooledFit | None:
    if not windows:
        return None
    gains = 3 if drift else 2
    gram = sum(window.gram for window in windows)[..., :gains, :gains]
    cross = sum(window.cross for window in windows)[..., :gains]
    energy = sum(window.energy for window in windows)
    samples = sum(window.samples for window in windows)

    scale = np.sqrt(np.maximum(np.einsum("ijkk->ijk", gram), 1e-300))
    normalized = gram / (scale[..., :, None] * scale[..., None, :])
    theta = np.linalg.solve(normalized + 1e-12 * np.eye(gains), (cross / scale)[..., None])[..., 0] / scale
    rss = np.maximum(energy - np.einsum("ijk,ijk->ij", cross, theta), 0.0)
    i, j = np.unravel_index(int(np.argmin(rss)), rss.shape)
    best = np.append(theta[i, j], 0.0)[:3]
    ku = float(best[0])
    near = np.argwhere(rss <= NEAR_BEST * rss[i, j])
    params = ModelParams(ku, float(KV_GRID[i]), float(U_REF + best[1] / ku), float(best[2] / ku), float(TAU_GRID_S[j]))
    return PooledFit(
        params=params,
        rms_px=float(np.sqrt(rss[i, j] / samples)),
        windows=len(windows),
        samples=samples,
        kv_range=(float(KV_GRID[near[:, 0].min()]), float(KV_GRID[near[:, 0].max()])),
        tau_range_s=(float(TAU_GRID_S[near[:, 1].min()]), float(TAU_GRID_S[near[:, 1].max()])),
    )
