"""Check where the drone was against a film of the flight, independent of vision's points.

Patches of the picture at the start position are looked for directly in later pictures, and the camera
pose is solved from them. The flight's own estimate stands next to it. Prints a short report only.
"""
import argparse
from pathlib import Path

import numpy as np

from film.frames import Film, read_film
from film.patches import find_patches, strong_corners
from film.pose import CHANNELS, inverse_depths, project, solve
from flightlog.journal import Flight, read_journal

CENTER = np.array([160.0, 100.0])
MIN_PATCHES = 10
MOTION_FIELDS = ("height_px", "sideways_px", "forward_px", "roll_deg", "pitch_deg", "yaw_deg")


def estimated(flight: Flight, time_s: float) -> np.ndarray:
    """The flight's motion from its anchored picture."""
    motion = flight.motion
    values = np.array([np.interp(time_s, motion["t_s"], motion[name]) for name in MOTION_FIELDS])
    values[0] -= motion["height_px"][0]
    return np.nan_to_num(values)


def check(flight: Flight, film: Film, every_s: float) -> None:
    starts = {phase.name: phase.t_s for phase in flight.phases}
    anchor_s, landing_s = flight.anchors_s[0], starts["land"]
    takeoff_s = next(later.t_s for earlier, later in zip(flight.phases, flight.phases[1:]) if earlier.name == "verify_still")

    def picture_at(time_s: float) -> np.ndarray:
        return film.at(flight.start_us + time_s * 1e6)

    anchored = picture_at(anchor_s)
    corners = strong_corners(anchored)
    still = np.zeros_like(corners, float)
    on_ground = find_patches(anchored, picture_at(takeoff_s - 0.2), corners, still, (4, 4), (26, 3))
    known = ~np.isnan(on_ground[:, 0])
    corners, reference = corners[known], corners[known] - CENTER
    depths = inverse_depths(on_ground[known] - CENTER, reference, float(flight.motion["height_px"][0]))

    print(f"{len(corners)} patches; px of height and degrees from the anchored picture: {', '.join(CHANNELS)}")
    print("   t, s  patches  error | by the film                                | by the flight")
    differences = []
    for time_s in np.append(np.arange(anchor_s + 1.0, landing_s, every_s), landing_s - 0.3):
        flown = estimated(flight, time_s)
        shift = project(flown, reference, depths) - reference
        found = find_patches(anchored, picture_at(time_s), corners, shift, (6, 6), (6, 6))
        seen = ~np.isnan(found[:, 0])
        if seen.sum() < MIN_PATCHES:
            print(f"  {time_s:6.1f}  {seen.sum():5d}  too few")
            continue
        filmed, error = solve(reference[seen], depths[seen], found[seen] - CENTER, flown)
        differences.append(flown - filmed)
        print(f"  {time_s:6.1f}  {seen.sum():5d}  {error:.3f} | {_row(filmed)} | {_row(flown)}")
    if differences:
        print("rms of flight - film: " + _row(np.sqrt(np.mean(np.square(differences), axis=0))))


def _row(values: np.ndarray) -> str:
    return " ".join(f"{value:+6.2f}" for value in values)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("session", type=Path)
    parser.add_argument("film", type=Path, help="file written by vision-film.exe during the flight")
    parser.add_argument("--every", type=float, default=10.0, help="seconds between the checked pictures")
    args = parser.parse_args()
    check(read_journal(args.session / "journal.bin").flights[0], read_film(args.film), args.every)


if __name__ == "__main__":
    main()
