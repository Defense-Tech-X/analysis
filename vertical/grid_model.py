"""The vertical model on a uniform time grid:

    h' = v,  v' = ku*(u(t - tau) - u_eq(t)) - kv*v,  u_eq(t) = u_eq + drift*(t - T_REF_S)

t is the time from the start of the flight: the hover throttle may creep up as the battery sags.
The logged throttle is held between clouds and delayed by tau. On a grid of DT_S the model is an
exact first-order recursion, run as a filter, so it can be evaluated thousands of times (fits over
kv and tau, forecasts from every point of every flight).

The throttle enters as u - U_REF: the throttle hardly moves from ~12000, and the offset keeps the
throttle response apart from the constant one in the fits.
"""
from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

from flightlog.record import VerticalRecord

DT_S = 0.01
U_REF = 12000.0
T_REF_S = 20.0


@dataclass(frozen=True)
class ModelParams:
    ku: float
    kv: float
    u_eq: float
    drift_per_s: float
    tau_s: float

    def gains(self) -> np.ndarray:
        """Coefficients of the throttle, constant and time responses."""
        return np.array([self.ku, self.ku * (self.u_eq - U_REF), self.ku * self.drift_per_s])


@dataclass(frozen=True)
class Responses:
    """Height and speed on the grid for a unit of each term, columns (h0, v0, then the gains)."""

    height: np.ndarray
    speed: np.ndarray


def delayed_throttle(record: VerticalRecord, t0_s: float, steps: int, tau_s: float) -> np.ndarray:
    """Throttle minus U_REF held on each grid step [t0 + n*DT, t0 + (n+1)*DT), delayed by tau."""
    times = t0_s + DT_S * np.arange(steps) - tau_s
    index = np.searchsorted(record.time_s, times, side="right") - 1
    return record.throttle[np.maximum(index, 0)] - U_REF


def responses(throttle: np.ndarray, kv: float, t0_s: float) -> Responses:
    """Unit responses on grid points 0..len(throttle); the time input starts at t0 of the flight."""
    steps = len(throttle)
    decay_step = np.exp(-kv * DT_S)
    lag_step = -np.expm1(-kv * DT_S) / kv
    rise_step = (DT_S - lag_step) / kv

    elapsed = DT_S * np.arange(steps + 1)
    decay = np.exp(-kv * elapsed)
    lag = -np.expm1(-kv * elapsed) / kv

    step = (decay_step, lag_step, rise_step)
    height_u, speed_u = _zero_state(throttle, *step)
    height_1, speed_1 = _zero_state(np.ones(steps), *step)
    height_t, speed_t = _zero_state(t0_s + elapsed[:-1] + 0.5 * DT_S - T_REF_S, *step)
    ones, zeros = np.ones(steps + 1), np.zeros(steps + 1)
    height = np.column_stack([ones, lag, height_u, -height_1, -height_t])
    speed = np.column_stack([zeros, decay, speed_u, -speed_1, -speed_t])
    return Responses(height, speed)


def _zero_state(inputs: np.ndarray, decay_step: float, lag_step: float, rise_step: float):
    speed = lfilter([0.0, lag_step], [1.0, -decay_step], np.append(inputs, 0.0))
    height = np.concatenate([[0.0], np.cumsum(lag_step * speed[:-1] + rise_step * inputs)])
    return height, speed


def grid_index(times_s: np.ndarray, t0_s: float) -> np.ndarray:
    return np.rint((times_s - t0_s) / DT_S).astype(int)
