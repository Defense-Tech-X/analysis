import numpy as np

from flightlog.record import Segment
from vertical.fit import KV_BOUNDS, TauPoint, VerticalFit

TAU_PLATEAU_TOLERANCE = 0.05
TAU_FLAT_WIDTH_S = 0.2
RIDGE_CORRELATION = 0.95
POOR_FIT_SHARE = 0.05


def tau_plateau(fit: VerticalFit) -> list[TauPoint]:
    """Tau grid nodes whose rms is within the tolerance of the best one."""
    limit = fit.rms_px * (1 + TAU_PLATEAU_TOLERANCE)
    return [point for point in fit.tau_profile if point.rms_px <= limit]


def fit_flags(fit: VerticalFit, segments: list[Segment]) -> list[str]:
    """Reasons not to trust the free fit as a model of this flight."""
    flags = []
    if fit.params.ku <= 0:
        flags.append("nonphysical-ku")
    if not KV_BOUNDS[0] * 1.01 < fit.params.kv < KV_BOUNDS[1] * 0.99:
        flags.append("kv-at-bound")
    if fit.rms_px > POOR_FIT_SHARE * _height_span(segments):
        flags.append("poor-fit")
    plateau = tau_plateau(fit)
    if plateau[-1].tau_s - plateau[0].tau_s >= TAU_FLAT_WIDTH_S:
        flags.append("tau-flat")
    if abs(fit.ku_kv_corr) > RIDGE_CORRELATION:
        flags.append("ku-kv-ridge")
    return flags


def is_trusted(flags: list[str]) -> bool:
    """Ridge and flat tau widen the error bars but leave the fit usable."""
    return not {"nonphysical-ku", "kv-at-bound", "poor-fit"} & set(flags)


def _height_span(segments: list[Segment]) -> float:
    heights = np.concatenate([segment.height_px for segment in segments])
    return float(heights.max() - heights.min())
