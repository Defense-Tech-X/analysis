"""Reader of the flight journal `journal.bin` written by plant (plant/journal/JournalFormat.hpp).

The layout here mirrors that header. Every record's size is checked against it, so a
format change on one side fails loudly on the other.
"""
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

JOURNAL_FILE = "journal.bin"
MAGIC = b"BPLJ"
VERSION = 5
# Version 1 lacks the flight ending, version 2 the scene anchor and the motion channels, version 3
# the forward and pitch channels, version 4 the yaw channel.
OLDEST_VERSION = 1

FILE_HEADER = np.dtype([("magic", "S4"), ("version", "<u2"), ("reserved", "<u2")])
RECORD_HEADER = np.dtype([("kind", "<u2"), ("reserved", "<u2"), ("bytes", "<u4"), ("t_us", "<u8")])
CLOUD_HEAD = np.dtype([
    ("sequence", "<u8"), ("capture_us", "<u8"), ("width", "<u2"), ("height", "<u2"),
    ("throttle", "<u2"), ("count", "<u2"),
])
POINT = np.dtype([("id", "<u8"), ("x", "<f4"), ("y", "<f4"), ("track_error", "<f4")])
VERTICAL = np.dtype([
    ("sequence", "<u8"), ("measure_us", "<u8"), ("height_px", "<f8"), ("speed_px_s", "<f8"),
    ("quality", "<f4"), ("throttle", "<u2"), ("height_points", "<u2"), ("speed_frames", "<u2"),
    ("speed_points", "<u2"), ("normalization", "<u2"), ("flags", "u1"), ("height_reason", "u1"),
    ("speed_reason", "u1"), ("reserved", "u1", (3,)),
])
MOTION = np.dtype([
    ("sequence", "<u8"), ("height_px", "<f8"), ("sideways_px", "<f8"), ("forward_px", "<f8"), ("roll_deg", "<f8"),
    ("pitch_deg", "<f8"), ("yaw_deg", "<f8"), ("residual_px", "<f4"), ("points", "<u2"), ("valid", "u1"), ("reserved", "u1"),
])
MOTION_VERSION_4 = np.dtype([(name, MOTION.fields[name][0]) for name in MOTION.names if name != "yaw_deg"])
MOTION_VERSION_3 = np.dtype([
    ("sequence", "<u8"), ("height_px", "<f8"), ("sideways_px", "<f8"), ("roll_deg", "<f8"), ("reserved_px", "<f8"),
    ("residual_px", "<f4"), ("points", "<u2"), ("valid", "u1"), ("reserved", "u1"),
])
STICK = np.dtype([
    ("throttle", "<u2"), ("yaw", "<u2"), ("pitch", "<u2"), ("roll", "<u2"),
    ("flight_mode", "u1"), ("reserved", "u1"),
])
EXPECTED_SIZES = {FILE_HEADER: 8, RECORD_HEADER: 16, CLOUD_HEAD: 24, POINT: 20, VERTICAL: 52, MOTION: 64, MOTION_VERSION_4: 56, MOTION_VERSION_3: 48, STICK: 10}

(SESSION, FLIGHT_START, PHASE_START, EVENT, CLOUD, VERTICAL_REPORT, VERTICAL_RESTART, STICK_SENT, FLIGHT_END,
 SCENE_ANCHOR, MOTION_REPORT) = range(1, 12)

HEIGHT_VALID, SPEED_VALID, ZERO_MOTION, ROTATION, LOW_INFORMATION = (1 << bit for bit in range(5))
OUTCOMES = ("completed", "failed", "aborted")
ENDINGS = ("not recorded", "landed", "throttle cut")
INVALID_REASONS = ("none", "scale-unlocked", "too-few-points", "too-few-frames", "time-gap", "non-positive-dt")

for _dtype, _size in EXPECTED_SIZES.items():
    assert _dtype.itemsize == _size, f"journal layout drifted: {_dtype} is {_dtype.itemsize} bytes, not {_size}"


@dataclass(frozen=True)
class Phase:
    t_s: float
    name: str
    intent: str


@dataclass(frozen=True)
class Note:
    t_s: float
    text: str


@dataclass(frozen=True)
class Outcome:
    t_s: float
    kind: str
    phase: str
    message: str
    # How the throttle came down: landed, throttle cut, or not recorded (version 1 journal).
    ending: str = "not recorded"


@dataclass
class Flight:
    """One flight. Times are seconds from the flight start record."""

    index: int
    flight_id: int
    start_us: int
    phases: list[Phase] = field(default_factory=list)
    notes: list[Note] = field(default_factory=list)
    restarts_s: list[float] = field(default_factory=list)
    anchors_s: list[float] = field(default_factory=list)
    outcome: Outcome | None = None
    # One row per cloud: t_s, throttle handed to the estimator, point count, median track error.
    clouds: np.ndarray = None
    # One row per estimator report: the JournalVertical fields plus t_s and measure_s.
    vertical: np.ndarray = None
    # One row per cloud after the scene anchor: t_s plus the JournalMotion fields.
    motion: np.ndarray = None
    # One row per stick written to the controller: t_s plus the JournalStick fields.
    sticks: np.ndarray = None

    @property
    def duration_s(self) -> float:
        if self.outcome is not None:
            return self.outcome.t_s
        times = [array["t_s"][-1] for array in (self.clouds, self.vertical, self.sticks) if len(array)]
        return float(max(times, default=0.0))

    @property
    def status(self) -> str:
        return self.outcome.kind if self.outcome else "unfinished"


@dataclass(frozen=True)
class Journal:
    path: Path
    session_id: int
    experiment: str
    model: dict
    flights: list[Flight]
    truncated: bool


CLOUD_ROW = np.dtype([("t_s", "<f8"), ("sequence", "<u8"), ("throttle", "<u2"), ("count", "<u2"),
                      ("track_error_median", "<f4")])
VERTICAL_ROW = np.dtype([("t_s", "<f8"), ("measure_s", "<f8")] + [(name, VERTICAL.fields[name][0])
                        for name in VERTICAL.names if name != "reserved"])
MOTION_ROW = np.dtype([("t_s", "<f8")] + [(name, MOTION.fields[name][0]) for name in MOTION.names if not name.startswith("reserved")])
STICK_ROW = np.dtype([("t_s", "<f8")] + [(name, STICK.fields[name][0]) for name in STICK.names if name != "reserved"])


def read_journal(path: Path) -> Journal:
    """Parse a whole journal; a record cut short by a crash ends it."""
    data = path.read_bytes()
    header = np.frombuffer(data, FILE_HEADER, count=1)[0]
    if header["magic"] != MAGIC:
        raise ValueError(f"{path}: not a flight journal")
    if not OLDEST_VERSION <= header["version"] <= VERSION:
        raise ValueError(f"{path}: journal version {header['version']}, this reader knows {OLDEST_VERSION}..{VERSION}")

    builder = _JournalBuilder(path, int(header["version"]))
    offset = FILE_HEADER.itemsize
    truncated = False
    while offset < len(data):
        if offset + RECORD_HEADER.itemsize > len(data):
            truncated = True
            break
        record = np.frombuffer(data, RECORD_HEADER, count=1, offset=offset)[0]
        start = offset + RECORD_HEADER.itemsize
        end = start + int(record["bytes"])
        if end > len(data):
            truncated = True
            break
        builder.add(int(record["kind"]), int(record["t_us"]), data[start:end])
        offset = end
    return builder.build(truncated)


class _JournalBuilder:
    def __init__(self, path: Path, version: int):
        self.path = path
        self.version = version
        self.session_id = 0
        self.experiment = "unknown"
        self.model = {}
        self.flights: list[Flight] = []
        self.rows: list[dict] = []

    def add(self, kind: int, t_us: int, payload: bytes) -> None:
        if kind == SESSION:
            self._session(payload)
            return
        if kind == FLIGHT_START:
            self._flight_start(t_us, payload)
            return
        if not self.flights:
            self._flight_start(t_us, np.uint64(0).tobytes())
        flight, rows = self.flights[-1], self.rows[-1]
        t_s = (t_us - flight.start_us) / 1e6
        if kind == PHASE_START:
            name, rest = _string(payload)
            intent, _ = _string(rest)
            flight.phases.append(Phase(t_s, name, intent))
        elif kind == EVENT:
            flight.notes.append(Note(t_s, _string(payload)[0]))
        elif kind == VERTICAL_RESTART:
            _expect(payload, 0, "vertical restart")
            flight.restarts_s.append(t_s)
        elif kind == SCENE_ANCHOR:
            _expect(payload, 0, "scene anchor")
            flight.anchors_s.append(t_s)
        elif kind == MOTION_REPORT:
            layout = {3: MOTION_VERSION_3, 4: MOTION_VERSION_4}.get(self.version, MOTION)
            _expect(payload, layout.itemsize, "motion")
            motion = np.frombuffer(payload, layout, count=1)[0]
            rows["motion"].append((t_s, *(motion[name] if name in layout.names else np.nan for name in MOTION_ROW.names[1:])))
        elif kind == CLOUD:
            rows["clouds"].append(_cloud_row(t_s, payload))
        elif kind == VERTICAL_REPORT:
            rows["vertical"].append(_vertical_row(t_s, flight.start_us, payload))
        elif kind == STICK_SENT:
            _expect(payload, STICK.itemsize, "stick")
            stick = np.frombuffer(payload, STICK, count=1)[0]
            rows["sticks"].append((t_s, *(stick[name] for name in STICK_ROW.names[1:])))
        elif kind == FLIGHT_END:
            phase, rest = _string(payload[1:])
            message, rest = _string(rest)
            ending = ENDINGS[rest[0]] if len(rest) else ENDINGS[0]
            flight.outcome = Outcome(t_s, OUTCOMES[payload[0]], phase, message, ending)

    def build(self, truncated: bool) -> Journal:
        for flight, rows in zip(self.flights, self.rows):
            flight.clouds = np.array(rows["clouds"], dtype=CLOUD_ROW)
            flight.vertical = np.array(rows["vertical"], dtype=VERTICAL_ROW)
            flight.motion = np.array(rows["motion"], dtype=MOTION_ROW)
            flight.sticks = np.array(rows["sticks"], dtype=STICK_ROW)
        return Journal(self.path, self.session_id, self.experiment, self.model, self.flights, truncated)

    def _session(self, payload: bytes) -> None:
        self.session_id = int(np.frombuffer(payload, "<u8", count=1)[0])
        self.experiment, rest = _string(payload[8:])
        model_text, _ = _string(rest)
        self.model = json.loads(model_text) if model_text else {}

    def _flight_start(self, t_us: int, payload: bytes) -> None:
        _expect(payload, 8, "flight start")
        flight_id = int(np.frombuffer(payload, "<u8", count=1)[0])
        self.flights.append(Flight(index=len(self.flights) + 1, flight_id=flight_id, start_us=t_us))
        self.rows.append({"clouds": [], "vertical": [], "motion": [], "sticks": []})


def _cloud_row(t_s: float, payload: bytes) -> tuple:
    head = np.frombuffer(payload, CLOUD_HEAD, count=1)[0]
    count = int(head["count"])
    _expect(payload, CLOUD_HEAD.itemsize + count * POINT.itemsize, "cloud")
    points = np.frombuffer(payload, POINT, count=count, offset=CLOUD_HEAD.itemsize)
    error = float(np.median(points["track_error"])) if count else np.nan
    return t_s, head["sequence"], head["throttle"], count, error


def _vertical_row(t_s: float, start_us: int, payload: bytes) -> tuple:
    _expect(payload, VERTICAL.itemsize, "vertical")
    report = np.frombuffer(payload, VERTICAL, count=1)[0]
    measure_s = (int(report["measure_us"]) - start_us) / 1e6
    return (t_s, measure_s, *(report[name] for name in VERTICAL_ROW.names[2:]))


def _string(payload: bytes) -> tuple[str, bytes]:
    length = int.from_bytes(payload[:2], "little")
    if len(payload) < 2 + length:
        raise ValueError("journal string runs past its record")
    return payload[2:2 + length].decode("utf-8"), payload[2 + length:]


def _expect(payload: bytes, size: int, what: str) -> None:
    if len(payload) != size:
        raise ValueError(f"journal {what} record is {len(payload)} bytes, the layout says {size}")
