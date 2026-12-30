"""Forecasts of a flight on its own logged throttle.

At a point of the flight the state is what the model makes of the last history_s of measured
height (h0, v0 fitted on that history, the throttle known); from there the model runs
HORIZONS_S ahead on the logged throttle. The estimator's own speed is too noisy for a start
or a truth: the truth speed is the slope of the measured height around the target point.

Two baselines get the same history: a straight line through it goes on (keep-v), or the height
stays at the line's end (keep-h).
"""
from dataclasses import dataclass

import numpy as np

from flightlog.record import Segment
from vertical.grid_model import ModelParams, delayed_throttle, grid_index, responses

HORIZONS_S = (0.5, 1.0, 2.0, 3.0)
START_EVERY_S = 0.5
DEFAULT_HISTORY_S = 1.0
TRUTH_SPEED_HALF_S = 0.25


@dataclass(frozen=True)
class ForecastRow:
    flight: str
    regime: str
    horizon_s: float
    height_error_px: float
    speed_error_px_s: float
    hold_height_error_px: float
    hold_speed_error_px_s: float
    keep_speed_height_error_px: float
    keep_speed_speed_error_px_s: float


def forecast_rows(
    segments: list[Segment], flight: str, params: ModelParams, regime_of, history_s: float = DEFAULT_HISTORY_S
) -> list[ForecastRow]:
    rows = []
    for segment in segments:
        times = segment.time_s
        next_start = times[0] + history_s
        for start in range(len(times)):
            if times[start] < next_start:
                continue
            next_start = times[start] + START_EVERY_S
            first = int(np.searchsorted(times, times[start] - history_s))
            rows += _from_start(segment, first, start, flight, params, regime_of)
    return rows


def _from_start(segment: Segment, first: int, start: int, flight: str, params: ModelParams, regime_of):
    times, heights = segment.time_s, segment.height_px
    ends = [int(np.searchsorted(times, times[start] + horizon)) for horizon in HORIZONS_S]
    ends = [end for end in ends if end < len(times)]
    if not ends:
        return []
    steps = int(grid_index(times[ends[-1]], times[first]))
    model = responses(delayed_throttle(segment.record, times[first], steps, params.tau_s), params.kv, times[first])
    theta = _state_from_history(model, times[first:start + 1], heights[first:start + 1], params)
    slope, now_height = np.polyfit(times[first:start + 1] - times[start], heights[first:start + 1], 1)

    rows = []
    for horizon, end in zip(HORIZONS_S, ends):
        truth_speed = _truth_speed(times, heights, end)
        if truth_speed is None:
            continue
        at = int(grid_index(times[end], times[first]))
        elapsed = times[end] - times[start]
        height = heights[end]
        rows.append(ForecastRow(
            flight=flight,
            regime=regime_of(np.diff(heights[start:end + 1]) / np.diff(times[start:end + 1])),
            horizon_s=horizon,
            height_error_px=float(model.height[at] @ theta - height),
            speed_error_px_s=float(model.speed[at] @ theta - truth_speed),
            hold_height_error_px=float(now_height - height),
            hold_speed_error_px_s=float(0.0 - truth_speed),
            keep_speed_height_error_px=float(now_height + slope * elapsed - height),
            keep_speed_speed_error_px_s=float(slope - truth_speed),
        ))
    return rows


def _state_from_history(model, times: np.ndarray, heights: np.ndarray, params: ModelParams) -> np.ndarray:
    gains = params.gains()
    past = grid_index(times, times[0])
    forced = model.height[past, 2:] @ gains
    states = np.linalg.lstsq(model.height[past, :2], heights - forced, rcond=None)[0]
    return np.concatenate([states, gains])


def _truth_speed(times: np.ndarray, heights: np.ndarray, end: int) -> float | None:
    near = np.abs(times - times[end]) <= TRUTH_SPEED_HALF_S
    if np.count_nonzero(near) < 5:
        return None
    return float(np.polyfit(times[near], heights[near], 1)[0])
