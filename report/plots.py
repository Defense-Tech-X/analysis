from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from vertical.fit import VerticalFit
from vertical.model import trajectory
from vertical.session_fit import SessionFit

MEASURED = "#666666"
TEXT = "#191919"
GRID = "#e6e6e6"
FIT_STYLES = (
    ("free", "#257de0", "free fit"),
    ("at_reference_u_eq", "#f47230", "u_eq = reference"),
    ("reference", "#00b894", "reference as is"),
)


def plot_session(session: SessionFit, path: Path) -> None:
    """Measured vs simulated height and speed, throttle, and rms over the tau grid."""
    figure, (height_ax, speed_ax, throttle_ax, tau_ax) = plt.subplots(
        4, 1, figsize=(10, 11), gridspec_kw={"height_ratios": [3, 2, 1.5, 1.5]}
    )
    record = session.record
    figure.suptitle(f"{record.session_id}  {record.experiment}  {record.status}", color=TEXT)

    for segment in session.segments:
        height_ax.plot(segment.time_s, segment.height_px, ".", color=MEASURED, markersize=4)
        speed_ax.plot(segment.time_s, segment.speed_px_s, ".", color=MEASURED, markersize=4)
    height_ax.plot([], [], ".", color=MEASURED, label="measured")

    for attribute, color, label in FIT_STYLES:
        fit = getattr(session, attribute)
        if fit is not None:
            _plot_fit(height_ax, speed_ax, session, fit, color, f"{label}, rms {fit.rms_px:.2f} px")
            tau_ax.plot(
                [point.tau_s for point in fit.tau_profile],
                [point.rms_px for point in fit.tau_profile],
                "-o", color=color, linewidth=1.5, markersize=4, label=label,
            )

    throttle_ax.step(record.time_s, record.throttle, where="post", color=MEASURED, linewidth=1.5)
    for attribute, color, label in FIT_STYLES[:2]:
        fit = getattr(session, attribute)
        if fit is not None:
            throttle_ax.axhline(fit.params.u_eq, color=color, linewidth=1, linestyle="--",
                                label=f"u_eq {fit.params.u_eq:.0f} ({label})")

    _label(height_ax, "height, px", legend=True)
    _label(speed_ax, "speed, px/s")
    _label(throttle_ax, "throttle", legend=True)
    throttle_ax.set_xlabel("time from first cloud, s", color=TEXT)
    _label(tau_ax, "rms of height, px", legend=True)
    tau_ax.set_xlabel("throttle delay tau, s", color=TEXT)

    _share_time_axis(session, height_ax, speed_ax, throttle_ax)
    figure.tight_layout()
    figure.savefig(path, dpi=110)
    plt.close(figure)


def _plot_fit(height_ax, speed_ax, session: SessionFit, fit: VerticalFit, color: str, label: str) -> None:
    for segment, (h0, v0) in zip(session.segments, fit.initial_states):
        height, speed = trajectory(segment, fit.params, h0, v0)
        height_ax.plot(segment.time_s, height, color=color, linewidth=1.5, label=label)
        speed_ax.plot(segment.time_s, speed, color=color, linewidth=1.5)
        label = None


def _share_time_axis(session: SessionFit, *axes) -> None:
    start = min(segment.time_s[0] for segment in session.segments)
    stop = max(segment.time_s[-1] for segment in session.segments)
    margin = 0.05 * (stop - start)
    for ax in axes:
        ax.set_xlim(start - margin, stop + margin)
    flown = np.concatenate([segment.throttle for segment in session.segments])
    axes[-1].set_ylim(flown.min() - 500, flown.max() + 500)


def _label(ax, ylabel: str, legend: bool = False) -> None:
    ax.set_ylabel(ylabel, color=TEXT)
    ax.grid(color=GRID, linewidth=0.8)
    ax.tick_params(colors=MEASURED)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    if legend:
        ax.legend(frameon=False, fontsize=8, labelcolor=TEXT)
