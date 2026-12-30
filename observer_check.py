"""Check the speed observer of the vertical model on recorded flights.

For each observer pole the observer runs over every flight on its logged throttle and measured
height. Its speed is compared with the truth speed (slope of the measured height within 0.25 s
around the sample, which needs the future) next to the estimator's own speed; jitter is the
change of the speed from one cloud to the next, which the hold law turns into throttle.
Only samples above 3 px count (the model holds out of the ground cushion). Prints a short table.
"""
import argparse
from pathlib import Path

import numpy as np

from flightlog.session import read_vertical_records, session_dirs
from vertical.observer import gains_for_pole, observe
from vertical.reference import read_reference

ANALYSIS_DIR = Path(__file__).resolve().parent
DEFAULT_MODEL = ANALYSIS_DIR.parent / "plant" / "models" / "active.json"
POLES = (1.0, 2.0, 3.0, 4.0, 6.0)
GROUND_PX = 3.0
TRUTH_HALF_S = 0.25
STILL_PX_S = 0.5


def truth_speed(times: np.ndarray, heights: np.ndarray) -> np.ndarray:
    truth = np.full(len(times), np.nan)
    for k in range(len(times)):
        near = (np.abs(times - times[k]) <= TRUTH_HALF_S) & ~np.isnan(heights)
        if np.count_nonzero(near) >= 5 and times[near][0] <= times[k] - 0.8 * TRUTH_HALF_S \
                and times[near][-1] >= times[k] + 0.8 * TRUTH_HALF_S:
            truth[k] = np.polyfit(times[near], heights[near], 1)[0]
    return truth


def main() -> None:
    args = _parse_args()
    model = read_reference(args.model)
    records = [record for directory in session_dirs(args.paths) for record in read_vertical_records(directory)]
    truths = [truth_speed(record.time_s, record.height_px) for record in records]
    print(f"{len(records)} flights; model ku {model.ku:g} kv {model.kv:g} u_eq {model.u_eq:g}; "
          f"rms px/s against the truth speed, jitter = rms cloud-to-cloud change")
    print("speed from          | moving: rms   n  | still: rms   n  | jitter px/s | -> throttle at kV/kU")
    gain = model.kv / model.ku
    _print_row("estimator", records, truths, lambda record: record.speed_px_s, gain)
    for pole in POLES:
        gains = gains_for_pole(pole, model.kv)
        _print_row(
            f"observer p={pole:g}/s",
            records,
            truths,
            lambda record: observe(record.time_s, record.throttle, record.height_px, record.speed_px_s, model.ku,
                                   model.kv, model.u_eq, gains)[1],
            gain,
        )


def _print_row(name: str, records, truths, speed_of, gain: float) -> None:
    moving, still, jumps = [], [], []
    for record, truth in zip(records, truths):
        speed = speed_of(record)
        usable = (record.height_px >= GROUND_PX) & ~np.isnan(truth) & ~np.isnan(speed)
        error = speed[usable] - truth[usable]
        slow = np.abs(truth[usable]) < STILL_PX_S
        still += error[slow].tolist()
        moving += error[~slow].tolist()
        high = (record.height_px >= GROUND_PX) & ~np.isnan(speed)
        pairs = high[1:] & high[:-1]
        jumps += np.diff(speed)[pairs].tolist()
    jitter = _rms(jumps)
    print(f"{name:<19} | {_rms(moving):>10.2f} {len(moving):>5} | {_rms(still):>9.2f} {len(still):>5} | "
          f"{jitter:>11.3f} | {jitter * gain:>6.0f}")


def _rms(values: list) -> float:
    return float(np.sqrt(np.mean(np.square(values)))) if values else float("nan")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="+", type=Path, help="session directories or directories of sessions")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help=f"plant model (default {DEFAULT_MODEL})")
    return parser.parse_args()


if __name__ == "__main__":
    main()
