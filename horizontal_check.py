"""Fit the model of one horizontal axis over many flights and check it by forecasts on their logged sticks.

The stick coefficients and the drag are fitted once over all the flights. The push per degree is each
flight's own, because the px differ between flights; the plant learns it in the air. Then each flight
is forecast with the coefficients fitted on the others, next to those in the file. Prints a short
report only.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from horizontal.fit import fit_drag, fit_push, fit_tilt, forecast_errors
from horizontal.model import TiltModel, tilt_of_sticks
from horizontal.track import Track, read_track

AHEAD_S = (2.0, 4.0, 8.0)
ACTIVE_MODEL = Path(__file__).resolve().parent.parent / "plant" / "models" / "active.json"


def fitted(tracks: list[Track]) -> tuple[TiltModel, float]:
    tilt = fit_tilt(tracks)
    return tilt, fit_drag(tracks, tilt)


def in_file(path: Path, axis: str) -> tuple[TiltModel, float]:
    values = json.loads(path.read_text(encoding="utf-8"))[axis]
    return TiltModel(values["deadZone"], values["kTilt"], values["delayS"], values["lagS"]), values["kX"]


def describe(tilt: TiltModel, k_x: float) -> str:
    return (
        f"deadZone {tilt.dead_zone:.0f}  kTilt {tilt.k_tilt:.5f}  delayS {tilt.delay_s:.3f}  lagS {tilt.lag_s:.2f}"
        f"  kX {k_x:.2f}"
    )


def errors_text(track: Track, tilt: TiltModel, k_x: float) -> str:
    push = fit_push(track, tilt, k_x)
    tilt_error = tilt_of_sticks(track, tilt) - track.tilt_deg
    ahead = np.sqrt(np.mean(forecast_errors(track, tilt, push, AHEAD_S) ** 2, axis=0))
    return f"kA {push.k_a:.2f}, trim {push.trim_deg:+.3f} deg, tilt {np.std(tilt_error):.2f} deg, place " + " ".join(f"{error:.2f}" for error in ahead) + " px"


def main() -> None:
    args = _parse_args()
    tracks = [track for track in (read_track(path, args.axis) for path in args.sessions) if track is not None]
    print(f"{args.axis}: {len(tracks)} flights; forecast errors {', '.join(f'{ahead:.0f}' for ahead in AHEAD_S)} s ahead")
    subsets = [tracks]
    if len(tracks) > 1:
        subsets += [[other for other in tracks if other is not track] for track in tracks]
    with ProcessPoolExecutor(min(len(subsets), 6)) as pool:
        models = list(pool.map(fitted, subsets))
    active = in_file(args.model, args.axis)
    print("all flights  " + describe(*models[0]))
    print("in the file  " + describe(*active))
    for track, others in zip(tracks, models[1:] or models):
        seconds = track.time_s[-1] - track.time_s[0]
        print(f"  {track.flight} {seconds:3.0f} s: by the others {errors_text(track, *others)}"
              f" | by the file {errors_text(track, *active)}")


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("axis", choices=("sideways", "forward"))
    parser.add_argument("sessions", nargs="+", type=Path, help="session directories of accepted flights")
    parser.add_argument("--model", type=Path, default=ACTIVE_MODEL, help="model file to compare with")
    return parser.parse_args()


if __name__ == "__main__":
    main()
