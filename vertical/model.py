from dataclasses import dataclass

import numpy as np

from flightlog.record import Segment


@dataclass(frozen=True)
class VerticalParams:
    """h' = v,  v' = ku*(u(t - tau) - u_eq) - kv*v  (pixels, seconds, stick units)."""

    ku: float
    kv: float
    u_eq: float
    tau_s: float


def regressors(segment: Segment, kv: float, tau_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Height and speed at the segment samples as linear maps of (h0, v0, ku, ku*u_eq).

    For fixed kv and tau the model is linear in those four values, which lets the
    fit solve them exactly and search only over kv and tau.
    """
    elapsed = segment.time_s - segment.time_s[0]
    decay, lag, rise = _step_terms(kv, elapsed)
    height_u, speed_u = _delayed_throttle_response(segment, kv, tau_s)
    ones, zeros = np.ones_like(elapsed), np.zeros_like(elapsed)
    height = np.column_stack([ones, lag, height_u, -rise])
    speed = np.column_stack([zeros, decay, speed_u, -lag])
    return height, speed


def trajectory(segment: Segment, params: VerticalParams, h0: float, v0: float) -> tuple[np.ndarray, np.ndarray]:
    height, speed = regressors(segment, params.kv, params.tau_s)
    theta = np.array([h0, v0, params.ku, params.ku * params.u_eq])
    return height @ theta, speed @ theta


def _step_terms(kv: float, elapsed: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Free decay of v, speed after a unit step of v', height after that step."""
    decay = np.exp(-kv * elapsed)
    lag = -np.expm1(-kv * elapsed) / kv
    rise = (elapsed - lag) / kv
    return decay, lag, rise


def _delayed_throttle_response(segment: Segment, kv: float, tau_s: float) -> tuple[np.ndarray, np.ndarray]:
    """Zero-state response to the logged throttle held between samples and delayed by tau.

    Exact discretization over the merged timeline of sample times and delayed
    throttle switches, so the throttle is constant on every step.
    """
    record = segment.record
    switches = record.time_s + tau_s
    inside = switches[(switches > segment.time_s[0]) & (switches < segment.time_s[-1])]
    events = np.union1d(segment.time_s, inside)

    midpoints = 0.5 * (events[:-1] + events[1:])
    held = np.searchsorted(record.time_s, midpoints - tau_s, side="right") - 1
    throttle = record.throttle[np.maximum(held, 0)]
    decay, lag, rise = _step_terms(kv, np.diff(events))

    height = np.zeros(len(events))
    speed = np.zeros(len(events))
    h = v = 0.0
    steps = zip(throttle.tolist(), decay.tolist(), lag.tolist(), rise.tolist())
    for k, (u, d, l, r) in enumerate(steps, start=1):
        h, v = h + v * l + u * r, v * d + u * l
        height[k], speed[k] = h, v

    at_samples = np.searchsorted(events, segment.time_s)
    return height[at_samples], speed[at_samples]
