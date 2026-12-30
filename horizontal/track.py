"""One horizontal axis of a recorded flight: the stick sent, the tilt and the place seen."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from flightlog.journal import read_journal

STEP_S = 0.01
STICK_CENTER = 16384
# Before the channels were solved with all five of them the place along an axis was not measured apart.
CHANNELS = {"sideways": ("roll", "roll_deg", "sideways_px"), "forward": ("pitch", "pitch_deg", "forward_px")}


@dataclass(frozen=True)
class Track:
    """On a uniform grid of STEP_S from the anchor of the scene to the landing."""

    flight: str
    time_s: np.ndarray
    tilt_deg: np.ndarray
    place_px: np.ndarray
    stick_time_s: np.ndarray
    stick_counts: np.ndarray

    def sent(self, delay_s: float) -> np.ndarray:
        """Stick counts from the center in force delay_s before each moment of the grid."""
        index = np.searchsorted(self.stick_time_s, self.time_s - delay_s, side="right") - 1
        return self.stick_counts[np.maximum(index, 0)]


def read_track(session_dir: Path, axis: str) -> Track | None:
    """None when the flight has no landing or recorded no motion along the axis."""
    stick, tilt, place = CHANNELS[axis]
    for flight in read_journal(session_dir / "journal.bin").flights:
        motion = flight.motion[flight.motion["valid"] == 1] if len(flight.motion) else flight.motion
        landing = [phase.t_s for phase in flight.phases if phase.name == "land"]
        if not landing or not len(motion) or np.isnan(motion["forward_px"]).any():
            continue
        times = np.arange(motion["t_s"][0], landing[0], STEP_S)
        return Track(
            flight=session_dir.name,
            time_s=times,
            tilt_deg=np.interp(times, motion["t_s"], motion[tilt]),
            place_px=np.interp(times, motion["t_s"], motion[place]),
            stick_time_s=flight.sticks["t_s"],
            stick_counts=flight.sticks[stick].astype(float) - STICK_CENTER,
        )
    return None
