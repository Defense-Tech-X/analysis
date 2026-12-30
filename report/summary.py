from pathlib import Path

import numpy as np

from vertical.fit import VerticalFit
from vertical.model import VerticalParams
from vertical.quality import TAU_PLATEAU_TOLERANCE, is_trusted, tau_plateau
from vertical.session_fit import SessionFit

MODEL_LINE = "model: h' = v, v' = ku*(u(t - tau) - u_eq) - kv*v; output-error fit of h; +- is formal 1 sigma"


def format_summary(
    sessions: list[SessionFit],
    reference: VerticalParams | None,
    reference_path: Path | None,
    out_dir: Path,
) -> str:
    """Bounded text report: a few lines per session plus a cross-session line set."""
    lines = [MODEL_LINE, _reference_line(reference, reference_path), ""]
    for session in sessions:
        lines += _session_lines(session)
    if len(sessions) > 1:
        lines += _across_sessions(sessions)
    lines.append(f"details: {out_dir} (fits.csv, <session>.png)")
    return "\n".join(lines)


def _reference_line(reference: VerticalParams | None, path: Path | None) -> str:
    if reference is None:
        return "reference: none"
    return f"reference {path}: ku {reference.ku:g}  kv {reference.kv:g}  u_eq {reference.u_eq:.0f}"


def _session_lines(session: SessionFit) -> list[str]:
    record = session.record
    head = f"{record.session_id} {record.experiment} {record.status}"
    if not session.segments:
        return [f"{head} | {' '.join(session.flags)}", ""]

    throttle = np.concatenate([segment.throttle for segment in session.segments])
    height = np.concatenate([segment.height_px for segment in session.segments])
    samples = sum(len(segment.time_s) for segment in session.segments)
    airborne = sum(segment.duration_s for segment in session.segments)
    lines = [
        f"{head} | {len(session.segments)} win, {airborne:.1f} s, {samples} pts"
        f" | u {throttle.min():.0f}..{throttle.max():.0f} | h {height.min():.1f}..{height.max():.1f} px",
        f"  free       {_gains(session.free)}  u_eq {_pm(session.free, 'u_eq', 0)}"
        f"  corr(ku,kv) {session.free.ku_kv_corr:+.2f}  {_quality(session.free)}",
    ]
    plateau_line = _plateau_line(session.free)
    if plateau_line:
        lines.append(plateau_line)
    if session.at_reference_u_eq is not None:
        fit = session.at_reference_u_eq
        lines.append(f"  u_eq=ref   {_gains(fit)}  (u_eq {fit.params.u_eq:.0f} held)  {_quality(fit)}")
    if session.reference is not None:
        lines.append(f"  ref as is  {_quality(session.reference)}")
    lines.append(f"  flags      {' '.join(session.flags) or '-'}")
    lines.append("")
    return lines


def _gains(fit: VerticalFit) -> str:
    return f"ku {_pm(fit, 'ku', 5)}  kv {_pm(fit, 'kv', 3)}"


def _pm(fit: VerticalFit, name: str, decimals: int) -> str:
    value = getattr(fit.params, name)
    return f"{value:.{decimals}f} +- {fit.stderr[name]:.{decimals}f}"


def _quality(fit: VerticalFit) -> str:
    return f"rms {fit.rms_px:.3f} px  tau {fit.params.tau_s:.2f} s"


def _plateau_line(fit: VerticalFit) -> str | None:
    """Spread of the free fit over the delays that explain the data equally well."""
    plateau = tau_plateau(fit)
    if len(plateau) < 2:
        return None
    first, last = plateau[0].tau_s, plateau[-1].tau_s

    def spread(name: str, decimals: int) -> str:
        values = [getattr(point.params, name) for point in plateau]
        return f"{min(values):.{decimals}f}..{max(values):.{decimals}f}"

    return (
        f"             tau {first:.2f}..{last:.2f} s within {TAU_PLATEAU_TOLERANCE:.0%} of best rms:"
        f" ku {spread('ku', 5)}  kv {spread('kv', 3)}  u_eq {spread('u_eq', 0)}"
    )


def _across_sessions(sessions: list[SessionFit]) -> list[str]:
    trusted = [session for session in sessions if session.segments and is_trusted(session.flags)]
    lines = [f"across {len(trusted)} of {len(sessions)} sessions with a trusted free fit:"]
    if not trusted:
        return lines + [""]
    for name, decimals in (("ku", 5), ("kv", 3), ("u_eq", 0)):
        values = np.array([getattr(session.free.params, name) for session in trusted])
        lines.append(
            f"  {name:<5}median {np.median(values):.{decimals}f}"
            f"  range {values.min():.{decimals}f}..{values.max():.{decimals}f}"
        )
    with_reference = [session for session in trusted if session.reference is not None]
    if with_reference:
        ratios = [session.reference.rms_px / session.free.rms_px for session in with_reference]
        lines.append(f"  rms of reference as is / free fit: median {np.median(ratios):.1f}x")
    return lines + [""]
