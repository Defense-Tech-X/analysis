"""Events of a flight: what the phases noted plus what the journal shows on its own."""
from dataclasses import dataclass

import numpy as np

from flightlog.journal import HEIGHT_VALID, INVALID_REASONS, ROTATION, SPEED_VALID, Flight

# A validity state shorter than this is flicker, not a change.
STEADY_S = 0.3
ROTATION_MIN_S = 0.2
THROTTLE_JUMP = 500
# Jumps less than this apart belong to one burst; a burst this long is reported as one line.
BURST_GAP_S = 1.0
BURST_MIN_JUMPS = 3
FEW_POINTS = 20
CLOUD_GAP_S = 0.25
# A throttle jump or a height gain this close to a phase note is what the note already says.
EXPLAINED_WITHIN_S = 0.15


@dataclass(frozen=True)
class Event:
    t_s: float
    text: str
    # Phase notes and restarts are always kept; the rest fill the remaining room.
    essential: bool = False
    # Derived events that a phase note at the same moment already explains.
    explainable: bool = False


def flight_events(flight: Flight, max_events: int) -> tuple[list[Event], int]:
    """Events in time order, at most `max_events`, and how many were left out."""
    essential = [Event(note.t_s, note.text, True) for note in flight.notes]
    essential += [Event(t_s, "vertical scale restarted (new reference frame)", True) for t_s in flight.restarts_s]
    derived = (
        _validity_changes(flight, HEIGHT_VALID, "height", "height_reason")
        + _validity_changes(flight, SPEED_VALID, "speed", "speed_reason")
        + _rotation_stretches(flight)
        + _throttle_jumps(flight)
        + _tracking_trouble(flight)
    )
    notes_s = np.array([note.t_s for note in flight.notes])
    derived = [event for event in derived if not (event.explainable and _near(notes_s, event.t_s))]
    room = max(0, max_events - len(essential))
    derived.sort(key=lambda event: event.t_s)
    kept = sorted(essential + derived[:room], key=lambda event: event.t_s)
    return kept, max(0, len(derived) - room)


def _validity_changes(flight: Flight, flag: int, name: str, reason_field: str) -> list[Event]:
    vertical = flight.vertical
    if not len(vertical):
        return []
    valid = (vertical["flags"] & flag) != 0
    runs = _runs(valid)
    steady = [(start, stop) for start, stop in runs
              if vertical["t_s"][stop - 1] - vertical["t_s"][start] >= STEADY_S or stop == len(valid)]
    flickers = len(runs) - len(steady)
    events = []
    state = bool(valid[0])
    for start, _ in steady:
        if bool(valid[start]) == state:
            continue
        state = bool(valid[start])
        if state:
            text = f"{name} valid"
            if name == "height":
                text += f" (h={vertical['height_px'][start]:.2f} px)"
        else:
            text = f"{name} invalid: {INVALID_REASONS[vertical[reason_field][start]]}"
        events.append(Event(float(vertical["t_s"][start]), text, explainable=state and name == "height"))
    if flickers:
        first = next(start for start, stop in runs if (start, stop) not in steady)
        events.append(Event(float(vertical["t_s"][first]), f"{name} validity flickered {flickers} times (states < {STEADY_S} s)"))
    return events


def _rotation_stretches(flight: Flight) -> list[Event]:
    vertical = flight.vertical
    if not len(vertical):
        return []
    rotation = (vertical["flags"] & ROTATION) != 0
    events = []
    for start, stop in _runs(rotation):
        if not rotation[start]:
            continue
        start_s, stop_s = float(vertical["t_s"][start]), float(vertical["t_s"][stop - 1])
        if stop_s - start_s >= ROTATION_MIN_S:
            events.append(Event(start_s, f"rotation or extraneous motion until {stop_s:.1f} s"))
    return events


def _throttle_jumps(flight: Flight) -> list[Event]:
    """Single jumps one by one; a burst of them (a closed loop at work) as one line."""
    sticks = flight.sticks
    throttle = sticks["throttle"].astype(int)
    times = sticks["t_s"]
    jumps = np.flatnonzero(np.abs(np.diff(throttle)) >= THROTTLE_JUMP) + 1
    events = []
    for burst in _bursts(jumps, times):
        if len(burst) < BURST_MIN_JUMPS:
            events += [
                Event(float(times[index]), f"throttle {throttle[index - 1]} -> {throttle[index]}", explainable=True)
                for index in burst
            ]
            continue
        swing = throttle[burst[0] - 1:burst[-1] + 1]
        events.append(Event(
            float(times[burst[0]]),
            f"throttle jumps >= {THROTTLE_JUMP} {len(burst)} times until {times[burst[-1]]:.1f} s,"
            f" within {swing.min()}..{swing.max()}",
        ))
    return events


def _bursts(jumps: np.ndarray, times: np.ndarray) -> list[np.ndarray]:
    if not len(jumps):
        return []
    breaks = np.flatnonzero(np.diff(times[jumps]) > BURST_GAP_S) + 1
    return np.split(jumps, breaks)


def _tracking_trouble(flight: Flight) -> list[Event]:
    clouds = flight.clouds
    if not len(clouds):
        return [Event(0.0, "no point clouds at all")]
    events = []
    few = np.flatnonzero(clouds["count"] < FEW_POINTS)
    if len(few):
        events.append(Event(float(clouds["t_s"][few[0]]), f"few tracked points ({clouds['count'][few[0]]}) in {len(few)} clouds"))
    gaps = np.flatnonzero(np.diff(clouds["t_s"]) > CLOUD_GAP_S)
    for index in gaps[:3]:
        events.append(Event(float(clouds["t_s"][index]), f"no clouds for {clouds['t_s'][index + 1] - clouds['t_s'][index]:.2f} s"))
    return events


def _near(times_s: np.ndarray, t_s: float) -> bool:
    return bool(len(times_s)) and bool(np.min(np.abs(times_s - t_s)) <= EXPLAINED_WITHIN_S)


def _runs(values: np.ndarray) -> list[tuple[int, int]]:
    """[start, stop) index ranges of equal consecutive values."""
    edges = np.flatnonzero(np.diff(values.astype(int))) + 1
    bounds = [0, *edges.tolist(), len(values)]
    return list(zip(bounds[:-1], bounds[1:]))
