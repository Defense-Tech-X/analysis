from dataclasses import dataclass

from flightlog.airborne import airborne_segments, split_into_windows
from flightlog.record import Segment, VerticalRecord
from vertical.fit import VerticalFit, fit_free, fit_initial_states, fit_with_u_eq
from vertical.model import VerticalParams
from vertical.quality import fit_flags

WINDOW_S = 5.0


@dataclass(frozen=True)
class SessionFit:
    """Vertical model of one flight, three ways.

    free: ku, kv, u_eq all estimated.
    at_reference_u_eq: u_eq held at the reference, ku and kv estimated.
    reference: the reference model as is, only initial states estimated.

    Airborne segments are cut into windows of at most WINDOW_S, each with its
    own initial state (multiple shooting): an open-loop simulation of a nearly
    integrating channel over tens of seconds drifts and drives ku towards zero.
    """

    record: VerticalRecord
    segments: list[Segment]
    free: VerticalFit | None
    at_reference_u_eq: VerticalFit | None
    reference: VerticalFit | None
    flags: list[str]


def fit_session(record: VerticalRecord, reference: VerticalParams | None) -> SessionFit:
    segments = split_into_windows(airborne_segments(record), WINDOW_S)
    if not segments:
        return SessionFit(record, [], None, None, None, ["no-airborne-segment"])

    free = fit_free(segments)
    at_reference_u_eq = fit_with_u_eq(segments, reference.u_eq) if reference else None
    as_reference = fit_initial_states(segments, reference) if reference else None
    return SessionFit(record, segments, free, at_reference_u_eq, as_reference, fit_flags(free, segments))
