import numpy as np

from flightlog.record import Segment, VerticalRecord

MIN_SEGMENT_S = 1.0


def airborne_segments(record: VerticalRecord, min_duration_s: float = MIN_SEGMENT_S) -> list[Segment]:
    """Contiguous runs of valid visual height, at least `min_duration_s` long.

    The vertical estimator reports height only after the cloud has moved, so a
    valid run is the airborne part of the flight.
    """
    valid = ~np.isnan(record.height_px)
    edges = np.flatnonzero(np.diff(np.concatenate([[0], valid.astype(int), [0]])))
    runs = zip(edges[0::2], edges[1::2])
    segments = [Segment(record, int(start), int(stop)) for start, stop in runs]
    return [segment for segment in segments if segment.duration_s >= min_duration_s]


def above_ground(segments: list[Segment], min_height_px: float) -> list[Segment]:
    """Parts of the segments at or above `min_height_px`, out of the ground cushion."""
    parts = []
    for segment in segments:
        high = segment.height_px >= min_height_px
        edges = np.flatnonzero(np.diff(np.concatenate([[0], high.astype(int), [0]])))
        parts += [
            Segment(segment.record, segment.start + int(first), segment.start + int(last))
            for first, last in zip(edges[0::2], edges[1::2])
        ]
    return [part for part in parts if part.duration_s >= MIN_SEGMENT_S]


def split_into_windows(segments: list[Segment], max_window_s: float) -> list[Segment]:
    """Cut every segment into equal windows no longer than `max_window_s`."""
    windows = []
    for segment in segments:
        count = max(1, int(np.ceil(segment.duration_s / max_window_s)))
        cuts = np.linspace(segment.time_s[0], segment.time_s[-1], count + 1)[1:-1]
        bounds = [0, *np.searchsorted(segment.time_s, cuts).tolist(), len(segment.time_s)]
        windows += [
            Segment(segment.record, segment.start + first, segment.start + last)
            for first, last in zip(bounds[:-1], bounds[1:])
        ]
    return windows
