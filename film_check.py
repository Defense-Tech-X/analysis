"""Check where the drone was against a film of the flight, independent of vision's points.

Patches of the picture at the start position are looked for directly in later pictures, which are first
turned to the tilt of that one, and the camera pose is solved from them. The flight's own estimate stands next to it. Prints a short report only.
"""
import argparse
from pathlib import Path

import numpy as np

from film.frames import Film, read_film
from film.patches import find_patches, strong_corners
from film.pose import CHANNELS, error_px, inverse_depths, level_rays, project, solve_together, turned_places
from film.turn import turn_picture
from flightlog.journal import Flight, read_journal

MIN_PATCHES = 10
MOTION_FIELDS = ("height_px", "sideways_px", "forward_px", "roll_deg", "pitch_deg", "yaw_deg")


def estimated(flight: Flight, time_s: float) -> np.ndarray:
    """The flight's motion from the takeoff."""
    motion = flight.motion
    return np.nan_to_num([np.interp(time_s, motion["t_s"], motion[name]) for name in MOTION_FIELDS])


def check(flight: Flight, film: Film, every_s: float) -> None:
    starts = {phase.name: phase.t_s for phase in flight.phases}
    anchor_s, landing_s = flight.anchors_s[0], starts["land"]
    takeoff_s = next(later.t_s for earlier, later in zip(flight.phases, flight.phases[1:]) if earlier.name == "verify_still")

    def picture_at(time_s: float) -> np.ndarray:
        return film.at(flight.start_us + time_s * 1e6)

    anchored = picture_at(anchor_s)
    origin, resting = estimated(flight, anchor_s), np.zeros(len(CHANNELS))

    def find(time_s: float, motion: np.ndarray, places: np.ndarray, shift: np.ndarray, reach_x: tuple, reach_y: tuple) -> np.ndarray:
        turned = turn_picture(picture_at(time_s), motion, to_tilt_of=origin)
        return turned_places(find_patches(anchored, turned, places, shift, reach_x, reach_y), origin, motion)

    corners = strong_corners(anchored)
    on_ground = find(takeoff_s - 0.2, resting, corners, np.zeros_like(corners, float), (8, 8), (26, 3))
    known = ~np.isnan(on_ground[:, 0])
    corners, on_ground = corners[known], on_ground[known]
    rays = level_rays(corners, origin)

    times = np.append(np.arange(anchor_s + 1.0, landing_s, every_s), landing_s - 0.3)
    flown = np.array([estimated(flight, time_s) for time_s in times])
    depths = inverse_depths(rays, origin, on_ground[None], resting[None])
    seen = np.array([
        find(time_s, motion, corners, turned_places(project(motion, rays, depths, origin), motion, origin) - corners, (6, 6), (6, 6))
        for time_s, motion in zip(times, flown)
    ])
    enough = np.sum(~np.isnan(seen[:, :, 0]), axis=1) >= MIN_PATCHES
    times, flown, seen = times[enough], flown[enough], seen[enough]
    filmed, depths = solve_together(rays, origin, on_ground, seen, flown)

    print(f"{len(corners)} patches, {np.sum(~enough)} pictures with too few; px and degrees from the takeoff: {', '.join(CHANNELS)}")
    print("   t, s  patches | by the film, its error                             | by the flight, its error")
    for time_s, places, film_motion, flight_motion in zip(times, seen, filmed, flown):
        errors = [error_px(motion, rays, depths, origin, places) for motion in (film_motion, flight_motion)]
        print(f"  {time_s:6.1f}  {np.sum(~np.isnan(places[:, 0])):5d}  | {_row(film_motion)}  {errors[0]:.2f} | {_row(flight_motion)}  {errors[1]:.2f}")
    print("rms of flight - film: " + _row(np.sqrt(np.mean(np.square(flown - filmed), axis=0))))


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
