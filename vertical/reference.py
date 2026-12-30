import json
from pathlib import Path

from vertical.model import VerticalParams


def read_reference(model_path: Path) -> VerticalParams:
    """Vertical parameters of a plant model file (schema 3); u_eq is stopClimbThrottle."""
    model = json.loads(model_path.read_text(encoding="utf-8"))
    vertical = model["vertical"]
    return VerticalParams(
        ku=float(vertical["kU"]),
        kv=float(vertical["kV"]),
        u_eq=float(model["sticks"]["stopClimbThrottle"]),
        tau_s=0.0,
    )
