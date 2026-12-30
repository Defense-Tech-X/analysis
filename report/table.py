import csv
from pathlib import Path

from vertical.session_fit import SessionFit

FIT_KINDS = ("free", "at_reference_u_eq", "reference")
COLUMNS = (
    "session", "experiment", "status", "fit", "ku", "ku_se", "kv", "kv_se", "u_eq", "u_eq_se",
    "ku_kv_corr", "tau_s", "rms_px", "segments", "samples", "airborne_s", "flags",
)


def write_fits_csv(sessions: list[SessionFit], path: Path) -> None:
    """One row per session and fit kind."""
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=COLUMNS)
        writer.writeheader()
        for session in sessions:
            for kind in FIT_KINDS:
                fit = getattr(session, kind)
                if fit is not None:
                    writer.writerow(_row(session, kind, fit))


def _row(session: SessionFit, kind: str, fit) -> dict:
    record = session.record
    return {
        "session": record.session_id,
        "experiment": record.experiment,
        "status": record.status,
        "fit": kind,
        "ku": fit.params.ku,
        "ku_se": fit.stderr.get("ku", ""),
        "kv": fit.params.kv,
        "kv_se": fit.stderr.get("kv", ""),
        "u_eq": fit.params.u_eq,
        "u_eq_se": fit.stderr.get("u_eq", ""),
        "ku_kv_corr": fit.ku_kv_corr,
        "tau_s": fit.params.tau_s,
        "rms_px": fit.rms_px,
        "segments": len(session.segments),
        "samples": sum(len(segment.time_s) for segment in session.segments),
        "airborne_s": sum(segment.duration_s for segment in session.segments),
        "flags": " ".join(session.flags) if kind == "free" else "",
    }
