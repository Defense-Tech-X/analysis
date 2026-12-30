"""Text of the digest and of a full-resolution window, written to be read by an LLM."""
import numpy as np

from digest.events import Event
from digest.windows import PhaseRows, Resolution
from flightlog.journal import (
    HEIGHT_VALID, INVALID_REASONS, LOW_INFORMATION, ROTATION, SPEED_VALID, ZERO_MOTION, Flight, Journal,
)

LEGEND = (
    "legend: t s from flight start; thr throttle stick in HID counts 0..32767, as commanded;"
    " h visual height px of this flight's scale, up +, its reference frame is taken after each scale restart;"
    " v vertical speed px/s, up +; q estimator quality 0..1; pts fewest tracked points in the row;"
    ' "-" invalid or absent'
)
FLAG_LETTERS = ((HEIGHT_VALID, "H"), (SPEED_VALID, "V"), (ZERO_MOTION, "Z"), (ROTATION, "R"), (LOW_INFORMATION, "L"))


def render_digest(
    journal: Journal,
    flight: Flight,
    resolution: Resolution,
    table: list[PhaseRows],
    events: list[Event],
    events_left_out: int,
) -> str:
    lines = [_title(journal, flight), LEGEND, _rows_rule(resolution), _model_line(journal.model)]
    lines.append("t,thr,h,v,q,pts")
    for part in table:
        if part.phase is not None:
            lines.append(f"[{part.phase.t_s:.1f} {part.phase.name}] {part.phase.intent}")
        lines += [_row_line(row) for row in part.rows]
    lines.append("events:")
    lines += [f"{event.t_s:.1f} {event.text}" for event in events]
    if events_left_out:
        lines.append(f"... {events_left_out} more derived events left out")
    lines.append(_outcome_line(flight))
    return "\n".join(lines)


def render_window(journal: Journal, flight: Flight, start_s: float, end_s: float, max_rows: int) -> str:
    vertical = flight.vertical[(flight.vertical["t_s"] >= start_s) & (flight.vertical["t_s"] <= end_s)]
    clouds = flight.clouds[(flight.clouds["t_s"] >= start_s) & (flight.clouds["t_s"] <= end_s)]
    sticks = flight.sticks[(flight.sticks["t_s"] >= start_s) & (flight.sticks["t_s"] <= end_s)]
    stride = max(1, int(np.ceil(len(vertical) / max_rows)))
    shown = "all shown" if stride == 1 else f"every {stride}th shown"
    points = {int(seq): int(count) for seq, count in zip(clouds["sequence"], clouds["count"])}
    lines = [
        f"{_title(journal, flight)}; window {start_s:.2f}..{end_s:.2f} s: {len(vertical)} estimator reports ({shown})",
        "t,thr,h,v,q,pts,h_pts,v_frames,flags  (flags: H height valid, V speed valid, Z zero motion,"
        " R rotation or extraneous motion, L low information; invalid h or v shows the reason)",
    ]
    for report in vertical[::stride]:
        lines.append(",".join([
            f"{report['t_s']:.3f}",
            str(report["throttle"]),
            _value_or_reason(report["flags"], HEIGHT_VALID, report["height_px"], report["height_reason"]),
            _value_or_reason(report["flags"], SPEED_VALID, report["speed_px_s"], report["speed_reason"]),
            f"{report['quality']:.2f}",
            str(points.get(int(report["sequence"]), "-")),
            str(report["height_points"]),
            str(report["speed_frames"]),
            "".join(letter for flag, letter in FLAG_LETTERS if report["flags"] & flag) or "-",
        ]))
    if len(sticks):
        writes = " ".join(f"{stick['t_s']:.3f}:{stick['throttle']}" for stick in sticks[:max_rows])
        lines.append(f"throttle written (t:thr): {writes}")
    return "\n".join(lines)


def _title(journal: Journal, flight: Flight) -> str:
    rate = len(flight.clouds) / flight.duration_s if flight.duration_s > 0 else 0.0
    return (
        f"# session {journal.session_id} {journal.experiment}, flight {flight.index} of {len(journal.flights)}:"
        f" {flight.status}, {flight.duration_s:.1f} s, {len(flight.clouds)} clouds ({rate:.1f} Hz)"
    )


def _rows_rule(resolution: Resolution) -> str:
    return (
        f"rows: {resolution.window_s:.1f} s windows inside each [phase]; a row 'a-b' merges windows whose h stays"
        f" within {resolution.height_tol_px:g} px and v within {resolution.speed_tol_px_s:g} px/s of its first window"
        f" while thr holds within {resolution.throttle_tol} or ramps one way; values are means, thr 'x..y' is a ramp"
        " from x to y, a single thr is the last"
    )


def _model_line(model: dict) -> str:
    sticks = model.get("sticks", {})
    vertical = model.get("vertical", {})
    return (
        f"model at start: u_lift {sticks.get('liftoffThrottle', '?')}, u_eq {sticks.get('stopClimbThrottle', '?')}, u_climb {sticks.get('climbOutThrottle', '?')},"
        f" k_u {vertical.get('kU', '?')}, k_v {vertical.get('kV', '?')}, k_h {vertical.get('kH', '?')};"
        " hold law u = u_eq - d/k_u - k_h/k_u*(h - h_ref) - k_v/k_u*(v - v_ref) on the observer's h, v, d (not the table's)"
    )


def _row_line(row) -> str:
    when = f"{row.start_s:.1f}" if row.windows == 1 else f"{row.start_s:.1f}-{row.end_s:.1f}"
    if row.throttle is None:
        throttle = "-"
    elif row.throttle_first != row.throttle and row.windows > 1:
        throttle = f"{row.throttle_first}..{row.throttle}"
    else:
        throttle = str(row.throttle)
    return f"{when},{throttle},{_number(row.height_px, 1)},{_number(row.speed_px_s, 1)},{_number(row.quality, 2)},{row.points}"


def _outcome_line(flight: Flight) -> str:
    outcome = flight.outcome
    if outcome is None:
        return "outcome: unfinished (the journal ends without a flight end record)"
    detail = f" in {outcome.phase}: {outcome.message}" if outcome.message else ""
    return f"outcome: {outcome.kind} at {outcome.t_s:.1f} s{detail}; ending: {outcome.ending}"


def _value_or_reason(flags: int, flag: int, value: float, reason: int) -> str:
    return f"{value:.2f}" if flags & flag else INVALID_REASONS[reason]


def _number(value: float, decimals: int) -> str:
    return "-" if np.isnan(value) else f"{value:.{decimals}f}"
