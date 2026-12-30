import json
from pathlib import Path

import numpy as np

from flightlog.record import VerticalRecord

CHANNEL_FILE = "visual_channel.jsonl"
EXPERIMENT_FILE = "experiment.json"


def read_vertical_record(session_dir: Path) -> VerticalRecord:
    """Read `visual_channel.jsonl` written by calibrate (VerticalChannelLog)."""
    rows = [json.loads(line) for line in _lines(session_dir / CHANNEL_FILE)]
    if not rows:
        raise ValueError(f"{session_dir / CHANNEL_FILE}: no samples")

    time_us = np.array([row["measurementTimestampUs"] for row in rows], dtype=float)
    experiment = _read_experiment(session_dir)
    return VerticalRecord(
        session_id=session_dir.name,
        experiment=experiment.get("experiment", "unknown"),
        status=experiment.get("status") or "unknown",
        time_s=(time_us - time_us[0]) / 1e6,
        throttle=np.array([row["throttle"] for row in rows], dtype=float),
        height_px=_valid_or_nan(rows, "visualHeightPx", "heightValid"),
        speed_px_s=_valid_or_nan(rows, "visualVerticalSpeedPxPerSecond", "speedValid"),
    )


def _lines(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield line


def _valid_or_nan(rows: list, value_key: str, valid_key: str) -> np.ndarray:
    return np.array(
        [row[value_key] if row[valid_key] else np.nan for row in rows],
        dtype=float,
    )


def _read_experiment(session_dir: Path) -> dict:
    path = session_dir / EXPERIMENT_FILE
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))
