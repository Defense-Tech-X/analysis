"""Text of the model check: fitted models and forecast errors against the baselines."""
import numpy as np

from vertical.forecast import HORIZONS_S, ForecastRow
from vertical.pooled_fit import PooledFit

REGIMES = ("climb", "descent", "hold", "all")
WORST_SHOWN = 5


def format_fit(name: str, fit: PooledFit | None) -> str:
    if fit is None:
        return f"{name:<8} no windows"
    p = fit.params
    return (
        f"{name:<8} ku {p.ku:.5f}  kv {p.kv:.3f} (5%: {fit.kv_range[0]:.3f}..{fit.kv_range[1]:.3f})  "
        f"u_eq {p.u_eq:.0f} at 20 s, drift {p.drift_per_s:+.1f}/s  tau {p.tau_s:.2f} s (5%: {fit.tau_range_s[0]:.2f}..{fit.tau_range_s[1]:.2f})  "
        f"rms {fit.rms_px:.3f} px  {fit.windows} windows, {fit.samples} pts"
    )


def format_forecasts(rows: list[ForecastRow]) -> str:
    lines = [
        "horizon regime    n   | h rms px: model  keep-v  keep-h | model bias | v rms px/s: model  keep-v  zero",
    ]
    for horizon in HORIZONS_S:
        for regime in REGIMES:
            chosen = [row for row in rows if row.horizon_s == horizon and (regime == "all" or row.regime == regime)]
            if not chosen:
                continue
            lines.append(
                f"{horizon:>5.1f} s {regime:<8}{len(chosen):>5} | "
                f"{_rms(chosen, 'height_error_px'):>14.2f} {_rms(chosen, 'keep_speed_height_error_px'):>7.2f} "
                f"{_rms(chosen, 'hold_height_error_px'):>7.2f} | {_mean(chosen, 'height_error_px'):>+10.2f} | "
                f"{_rms(chosen, 'speed_error_px_s'):>17.2f} {_rms(chosen, 'keep_speed_speed_error_px_s'):>7.2f} "
                f"{_rms(chosen, 'hold_speed_error_px_s'):>5.2f}"
            )
    return "\n".join(lines)


def format_worst_flights(rows: list[ForecastRow], horizon_s: float, experiments: dict[str, str]) -> str:
    flights = sorted({row.flight for row in rows})
    scored = []
    for flight in flights:
        chosen = [row for row in rows if row.flight == flight and row.horizon_s == horizon_s]
        if chosen:
            scored.append((_rms(chosen, "height_error_px"), _rms(chosen, "keep_speed_height_error_px"), flight, len(chosen)))
    scored.sort(reverse=True)
    lines = [f"flights by model h rms at {horizon_s:.1f} s (worst {WORST_SHOWN} of {len(scored)}; model / keep-v):"]
    lines += [
        f"  {flight} {experiments.get(flight, '?'):<14} {model:.2f} / {keep:.2f} px over {count}"
        for model, keep, flight, count in scored[:WORST_SHOWN]
    ]
    return "\n".join(lines)


def _rms(rows: list[ForecastRow], field: str) -> float:
    return float(np.sqrt(np.mean([getattr(row, field) ** 2 for row in rows])))


def _mean(rows: list[ForecastRow], field: str) -> float:
    return float(np.mean([getattr(row, field) for row in rows]))
