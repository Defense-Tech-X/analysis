from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class VerticalRecord:
    """One flight of the vertical visual channel, one row per point cloud.

    Times are seconds from the first cloud. Height and speed are NaN where the
    estimator marked them invalid.
    """

    session_id: str
    experiment: str
    status: str
    time_s: np.ndarray
    throttle: np.ndarray
    height_px: np.ndarray
    speed_px_s: np.ndarray


@dataclass(frozen=True)
class Segment:
    """Contiguous stretch of a record where the visual height is valid."""

    record: VerticalRecord
    start: int
    stop: int

    @property
    def time_s(self) -> np.ndarray:
        return self.record.time_s[self.start:self.stop]

    @property
    def height_px(self) -> np.ndarray:
        return self.record.height_px[self.start:self.stop]

    @property
    def speed_px_s(self) -> np.ndarray:
        return self.record.speed_px_s[self.start:self.stop]

    @property
    def throttle(self) -> np.ndarray:
        return self.record.throttle[self.start:self.stop]

    @property
    def duration_s(self) -> float:
        return float(self.time_s[-1] - self.time_s[0])
