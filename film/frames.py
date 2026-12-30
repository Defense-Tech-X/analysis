"""The film of a flight written by vision-film.exe."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

WIDTH, HEIGHT = 320, 200


@dataclass(frozen=True)
class Film:
    # Capture times on the clock of the flight journal, us.
    time_us: np.ndarray
    pictures: np.ndarray

    def at(self, time_us: float) -> np.ndarray:
        return self.pictures[int(np.argmin(np.abs(self.time_us - time_us)))]


def read_film(path: Path) -> Film:
    record = np.dtype([("time_us", "<u8"), ("picture", "u1", (HEIGHT, WIDTH))])
    size = path.stat().st_size // record.itemsize
    data = np.fromfile(path, record, count=size)
    return Film(data["time_us"].astype(float), data["picture"].astype(np.float32))
