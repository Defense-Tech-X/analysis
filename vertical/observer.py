"""Speed observer of the vertical model: the height is measured, the speed is estimated.

    h' = v,  v' = ku*(u - u_eq) - kv*v + d,  d' = 0,  corrected by the measured height.

d takes up a constant acceleration the model misses (a wrong u_eq), so it does not bias the
speed. The gains put the three error poles at -p: a larger p follows the height faster and lets
more of its noise through. Mirrors plant/estimate/VerticalObserver.
"""
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ObserverGains:
    height: float
    speed: float
    disturbance: float


def gains_for_pole(pole: float, kv: float) -> ObserverGains:
    height = 3.0 * pole - kv
    speed = 3.0 * pole * pole - height * kv
    return ObserverGains(height, speed, pole ** 3)


def observe(times_s: np.ndarray, throttle: np.ndarray, heights_px: np.ndarray, speeds_px_s: np.ndarray, ku: float, kv: float, u_eq: float,
            gains: ObserverGains) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Estimated height, speed and disturbance at each sample; starts at the first valid height
    with the speed measured there, predicts through invalid heights. NaN before the start."""
    count = len(times_s)
    h_out, v_out, d_out = (np.full(count, np.nan) for _ in range(3))
    started = False
    h = v = d = 0.0
    for k in range(count):
        if not started:
            if np.isnan(heights_px[k]):
                continue
            started, h, v, d = True, float(heights_px[k]), float(np.nan_to_num(speeds_px_s[k])), 0.0
        else:
            dt = float(times_s[k] - times_s[k - 1])
            acceleration = ku * (float(throttle[k - 1]) - u_eq) - kv * v + d
            h, v = h + v * dt, v + acceleration * dt
            if not np.isnan(heights_px[k]):
                error = float(heights_px[k]) - h
                h += gains.height * dt * error
                v += gains.speed * dt * error
                d += gains.disturbance * dt * error
        h_out[k], v_out[k], d_out[k] = h, v, d
    return h_out, v_out, d_out
