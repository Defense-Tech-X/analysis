"""Fit one vertical model over many flights and check it by forecasts on their logged throttle.

The coefficients are fitted once, on whole flights above the ground cushion: a coefficient of
the model is never fitted on a part of the data. Then each flight is forecast by the model fitted on all
the other flights, from the state its last --history seconds give, every 0.5 s, 0.5-3 s ahead, next to two baselines:
the speed stays (keep-v) and the height stays (keep-h). Prints a short report only.
"""
import argparse
from pathlib import Path

import numpy as np

from flightlog.airborne import above_ground, airborne_segments, split_into_windows
from flightlog.session import read_vertical_records, session_dirs
from report.model_report import format_fit, format_forecasts, format_worst_flights
from vertical.forecast import START_EVERY_S, forecast_rows
from vertical.pooled_fit import fit, forecast_stats, window_stats

GROUND_PX = 3.0
WINDOW_S = 3.0
REGIME_SPEED_PX_S = 0.5
WORST_AT_S = 2.0
FIT_HORIZON_S = 3.0


def regime_of(speeds: np.ndarray) -> str:
    mean = float(np.nanmean(speeds)) if np.any(~np.isnan(speeds)) else 0.0
    if mean > REGIME_SPEED_PX_S:
        return "climb"
    if mean < -REGIME_SPEED_PX_S:
        return "descent"
    return "hold"


def _regime_of_heights(heights: np.ndarray, times: np.ndarray) -> str:
    return regime_of(np.diff(heights) / np.diff(times))


def main() -> None:
    args = _parse_args()
    flights, experiments = {}, {}
    for session_dir in session_dirs(args.paths):
        for record in read_vertical_records(session_dir):
            segments = above_ground(airborne_segments(record), GROUND_PX)
            if segments:
                flights[record.session_id] = segments
                experiments[record.session_id] = record.experiment

    if args.fit == "windows":
        windows = [
            window_stats(window, flight, regime_of(window.speed_px_s))
            for flight, segments in flights.items()
            for window in split_into_windows(segments, WINDOW_S)
        ]
        how = f"output error of h over windows of <= {WINDOW_S:.0f} s, own (h0, v0) per window"
    else:
        windows = [
            entry
            for flight, segments in flights.items()
            for segment in segments
            for entry in forecast_stats(segment, flight, _regime_of_heights, args.history, FIT_HORIZON_S, START_EVERY_S)
        ]
        how = f"forecast error of h over {FIT_HORIZON_S:.0f} s after {args.history:.0f} s of history"
    print(f"{len(flights)} flights above {GROUND_PX:.0f} px, {len(windows)} fit entries; {how}")
    print("model: h' = v, v' = ku*(u(t - tau) - u_eq - drift*(t - 20 s)) - kv*v")
    drift = args.drift
    print(format_fit("all", fit(windows, drift)))

    rows = []
    for flight, segments in flights.items():
        others = fit([window for window in windows if window.flight != flight], drift)
        if others is not None:
            rows += forecast_rows(segments, flight, others.params, regime_of, args.history)
    print("\nforecasts, each flight by the model fitted without it:")
    print(format_forecasts(rows))
    print(format_worst_flights(rows, WORST_AT_S, experiments))


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="session directories or directories of sessions")
    parser.add_argument("--history", type=float, default=1.0, help="seconds of measured height behind a forecast start")
    parser.add_argument("--fit", choices=("forecast", "windows"), default="forecast", help="what the fit minimizes")
    parser.add_argument("--drift", action="store_true", help="let u_eq creep linearly over the flight")
    return parser.parse_args()


if __name__ == "__main__":
    main()
