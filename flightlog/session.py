"""A session directory as vertical records: one per flight of its journal, or one from the
legacy `visual_channel.jsonl` of sessions recorded before the journal (removed in S11)."""
from pathlib import Path

import numpy as np

from flightlog.channel_log import CHANNEL_FILE, read_vertical_record
from flightlog.journal import HEIGHT_VALID, JOURNAL_FILE, SPEED_VALID, Flight, Journal, read_journal
from flightlog.record import VerticalRecord

# Only flights that ended as planned go into the analysis.
NOT_ANALYZED = ("failed", "aborted", "unfinished")


def is_session(path: Path) -> bool:
    return (path / JOURNAL_FILE).exists() or (path / CHANNEL_FILE).exists()


def session_dirs(paths: list[Path]) -> list[Path]:
    """A path is a session if it holds a flight log, else its sessions are one level down."""
    sessions = []
    for path in paths:
        if is_session(path):
            sessions.append(path)
        else:
            sessions += sorted(child for child in path.iterdir() if is_session(child))
    return sessions


def read_vertical_records(session_dir: Path) -> list[VerticalRecord]:
    journal_path = session_dir / JOURNAL_FILE
    if not journal_path.exists():
        return [read_vertical_record(session_dir)]
    journal = read_journal(journal_path)
    return [_flight_record(session_dir, journal, flight) for flight in journal.flights if len(flight.vertical)]


def _flight_record(session_dir: Path, journal: Journal, flight: Flight) -> VerticalRecord:
    vertical = flight.vertical
    name = session_dir.name if len(journal.flights) == 1 else f"{session_dir.name}-{flight.index}"
    measure_s = vertical["measure_s"]
    return VerticalRecord(
        session_id=name,
        experiment=journal.experiment,
        status=flight.status,
        time_s=measure_s - measure_s[0],
        throttle=vertical["throttle"].astype(float),
        height_px=np.where(vertical["flags"] & HEIGHT_VALID, vertical["height_px"], np.nan),
        speed_px_s=np.where(vertical["flags"] & SPEED_VALID, vertical["speed_px_s"], np.nan),
    )
