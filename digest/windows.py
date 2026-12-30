"""The digest table: fixed windows per phase, quiet stretches merged, row count bounded."""
from dataclasses import dataclass

import numpy as np

from flightlog.journal import HEIGHT_VALID, SPEED_VALID, Flight, Phase


@dataclass(frozen=True)
class Resolution:
    window_s: float
    height_tol_px: float
    speed_tol_px_s: float
    throttle_tol: int


# Tried in order until the table fits; the first is the L2 default of 0.2 s windows. The
# throttle tolerance merges a closed-loop hold but keeps the 80-count sweep steps apart.
RESOLUTIONS = (
    Resolution(0.2, 0.3, 0.5, 25),
    Resolution(0.2, 0.6, 1.0, 50),
    Resolution(0.2, 1.2, 2.0, 100),
    Resolution(0.4, 1.2, 2.0, 100),
    Resolution(0.8, 2.4, 4.0, 200),
    Resolution(1.6, 4.8, 8.0, 400),
)


@dataclass(frozen=True)
class Row:
    start_s: float
    end_s: float
    windows: int
    # The commanded throttle at the start and at the end of the row; they differ on a ramp.
    throttle_first: int | None
    throttle: int | None
    height_px: float
    speed_px_s: float
    quality: float
    points: int


@dataclass(frozen=True)
class PhaseRows:
    phase: Phase | None
    rows: list[Row]


def digest_table(flight: Flight, max_rows: int) -> tuple[Resolution, list[PhaseRows]]:
    """The finest resolution whose merged table fits in `max_rows`."""
    for resolution in RESOLUTIONS:
        table = [PhaseRows(phase, _merge(rows, resolution)) for phase, rows in _windows(flight, resolution)]
        if sum(len(part.rows) for part in table) <= max_rows:
            break
    return resolution, table


def _windows(flight: Flight, resolution: Resolution) -> list[tuple[Phase | None, list[Row]]]:
    spans = _phase_spans(flight)
    throttle = None
    result = []
    for phase, start_s, end_s in spans:
        rows = []
        # A tail shorter than half a window joins the last window instead of making a row of its own.
        count = max(1, int(np.floor((end_s - start_s) / resolution.window_s + 0.5)))
        for index in range(count):
            window_start = start_s + index * resolution.window_s
            window_end = end_s if index == count - 1 else window_start + resolution.window_s
            row = _window_row(flight, window_start, window_end, throttle)
            throttle = row.throttle
            rows.append(row)
        result.append((phase, rows))
    return result


def _phase_spans(flight: Flight) -> list[tuple[Phase | None, float, float]]:
    """Each phase up to the next one; time before the first phase only if clouds came in it."""
    end_s = flight.duration_s
    starts = [phase.t_s for phase in flight.phases]
    first_start = starts[0] if starts else end_s
    spans = []
    if np.any(flight.clouds["t_s"] < first_start):
        spans.append((None, 0.0, first_start))
    bounds = starts[1:] + [end_s]
    spans += [(phase, phase.t_s, stop) for phase, stop in zip(flight.phases, bounds)]
    return [span for span in spans if span[2] > span[1]]


def _window_row(flight: Flight, start_s: float, end_s: float, previous_throttle: int | None) -> Row:
    vertical = flight.vertical[(flight.vertical["t_s"] >= start_s) & (flight.vertical["t_s"] < end_s)]
    clouds = flight.clouds[(flight.clouds["t_s"] >= start_s) & (flight.clouds["t_s"] < end_s)]
    height_ok = (vertical["flags"] & HEIGHT_VALID) != 0
    speed_ok = (vertical["flags"] & SPEED_VALID) != 0
    throttle = int(vertical["throttle"][-1]) if len(vertical) else previous_throttle
    return Row(
        start_s=start_s,
        end_s=end_s,
        windows=1,
        throttle_first=throttle,
        throttle=throttle,
        height_px=_mean(vertical["height_px"][height_ok]),
        speed_px_s=_mean(vertical["speed_px_s"][speed_ok]),
        quality=_mean(vertical["quality"]),
        points=int(clouds["count"].min()) if len(clouds) else 0,
    )


def _merge(rows: list[Row], resolution: Resolution) -> list[Row]:
    merged: list[list[Row]] = []
    for row in rows:
        if merged and _joins(merged[-1], row, resolution):
            merged[-1].append(row)
        else:
            merged.append([row])
    return [_combine(run) for run in merged]


def _joins(run: list[Row], row: Row, resolution: Resolution) -> bool:
    """h, v and tracking stay as in the run's first window; throttle holds level or ramps one way."""
    first = run[0]
    return (
        _throttle_level_or_ramp([window.throttle for window in run] + [row.throttle], resolution.throttle_tol)
        and (row.points == 0) == (first.points == 0)
        and _close(first.height_px, row.height_px, resolution.height_tol_px)
        and _close(first.speed_px_s, row.speed_px_s, resolution.speed_tol_px_s)
    )


def _throttle_level_or_ramp(throttles: list[int | None], tolerance: int) -> bool:
    if any(value is None for value in throttles):
        return all(value is None for value in throttles)
    steps = np.diff(throttles)
    level = all(abs(value - throttles[0]) <= tolerance for value in throttles)
    return level or bool(np.all(steps >= 0) or np.all(steps <= 0))


def _close(a: float, b: float, tolerance: float) -> bool:
    if np.isnan(a) or np.isnan(b):
        return bool(np.isnan(a) and np.isnan(b))
    return abs(a - b) <= tolerance


def _combine(run: list[Row]) -> Row:
    return Row(
        start_s=run[0].start_s,
        end_s=run[-1].end_s,
        windows=len(run),
        throttle_first=run[0].throttle_first,
        throttle=run[-1].throttle,
        height_px=_mean(np.array([row.height_px for row in run])),
        speed_px_s=_mean(np.array([row.speed_px_s for row in run])),
        quality=_mean(np.array([row.quality for row in run])),
        points=min(row.points for row in run),
    )


def _mean(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)
    values = values[~np.isnan(values)]
    return float(values.mean()) if len(values) else float("nan")
