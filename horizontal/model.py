"""The model of plant/model/HorizontalDynamics.hpp."""
from dataclasses import dataclass

import numpy as np

from horizontal.track import STEP_S, Track


@dataclass(frozen=True)
class TiltModel:
    dead_zone: float
    k_tilt: float
    delay_s: float
    lag_s: float


@dataclass(frozen=True)
class PushModel:
    k_a: float
    k_x: float
    trim_deg: float


def tilt_of_sticks(track: Track, model: TiltModel) -> np.ndarray:
    sent = track.sent(model.delay_s)
    command = model.k_tilt * np.sign(sent) * np.maximum(np.abs(sent) - model.dead_zone, 0.0)
    share = 1.0 - np.exp(-STEP_S / model.lag_s)
    tilt = np.empty_like(command)
    present = command[0]
    for index, target in enumerate(command):
        tilt[index] = present
        present += share * (target - present)
    return tilt


def place_response(push: np.ndarray, k_x: float) -> np.ndarray:
    """Place from rest at 0 under an acceleration, x' = v, v' = push - k_x v; one column per push."""
    place = np.zeros_like(push)
    speed = np.zeros(push.shape[1])
    for index in range(1, len(push)):
        place[index] = place[index - 1] + STEP_S * speed
        speed = speed + STEP_S * (push[index - 1] - k_x * speed)
    return place


def speed_response(samples: int, k_x: float) -> np.ndarray:
    """Place under a start speed of 1 px/s and no push."""
    return (1.0 - np.exp(-k_x * STEP_S * np.arange(samples))) / k_x
