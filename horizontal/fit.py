"""One horizontal model fitted over whole recorded flights at once.

First the tilt from the sticks, against the tilt seen. Then the push of that tilt, against the
place seen: over windows with their own start place and speed. The drag is one for all flights. Each
flight has its own push per degree, because the px differ between flights, and its own constant push,
the trim.
"""
import numpy as np
from scipy.optimize import least_squares

from horizontal.model import PushModel, TiltModel, place_response, speed_response, tilt_of_sticks
from horizontal.track import STEP_S, Track

# Shorter ones hardly tell the drag from the push.
WINDOW_S = 10.0
DRAGS = np.round(np.arange(0.1, 1.55, 0.05), 2)
TRUSTED_TILT_DEG = 0.1
TRUSTED_PLACE_PX = 0.2
THIN = 5


def fit_tilt(tracks: list[Track]) -> TiltModel:
    direction = 1.0 if sum(np.dot(track.sent(0.2), track.tilt_deg) for track in tracks) >= 0 else -1.0

    def errors(params: np.ndarray) -> np.ndarray:
        model = TiltModel(params[0], direction * params[1] / 1000.0, params[2], params[3])
        parts = [
            (tilt_of_sticks(track, model) + trim - track.tilt_deg)[::THIN]
            for track, trim in zip(tracks, params[4:])
        ]
        return np.concatenate(parts) / TRUSTED_TILT_DEG

    start = np.r_[150.0, 3.5, 0.05, 0.18, np.zeros(len(tracks))]
    low = np.r_[0.0, 0.5, 0.0, 0.02, -np.ones(len(tracks))]
    high = np.r_[600.0, 10.0, 0.2, 0.6, np.ones(len(tracks))]
    best = least_squares(errors, start, bounds=(low, high), loss="soft_l1", diff_step=1e-3, x_scale=np.abs(start) + 0.1).x
    return TiltModel(best[0], direction * best[1] / 1000.0, best[2], best[3])


def fit_drag(tracks: list[Track], tilt: TiltModel) -> float:
    """1/s, one for all the tracks; each has its own push per degree, as the px of the flights differ."""
    costs = {k_x: _fit_pushes(tracks, tilt, k_x)[1] for k_x in DRAGS}
    return float(min(costs, key=costs.get))


def fit_push(track: Track, tilt: TiltModel, k_x: float) -> PushModel:
    """The push per degree in the px of the track's flight, which PushLearner of the plant finds in the
    air, and the trim of the flight."""
    per_degree, constant = _fit_pushes([track], tilt, k_x)[0]
    return PushModel(float(per_degree), k_x, float(constant / per_degree))


def _fit_pushes(tracks: list[Track], tilt: TiltModel, k_x: float) -> tuple[np.ndarray, float]:
    """Push per degree and constant push of every track, in turn; the cost of the fit."""
    rows, targets = [], []
    for number, track in enumerate(tracks):
        for response, place in _windows(track, tilt, k_x):
            push = np.zeros((len(place), 2 * len(tracks)))
            push[:, 2 * number:2 * number + 2] = response[:, :2]
            own = response[:, 2:]
            rest = np.eye(len(place)) - own @ np.linalg.pinv(own)
            rows.append(rest @ push)
            targets.append(rest @ place)
    gains, cost = _robust(np.vstack(rows), np.concatenate(targets), TRUSTED_PLACE_PX)
    return gains, cost


def forecast_errors(track: Track, tilt: TiltModel, push: PushModel, ahead_s: tuple[float, ...]) -> np.ndarray:
    """Place errors ahead of every window's first second, which gives the state."""
    windows = list(_windows(track, tilt, push.k_x))
    known = int(1.0 / STEP_S / THIN)
    errors = []
    for response, place in windows:
        left = place - push.k_a * (response[:, 0] + push.trim_deg * response[:, 1])
        own = response[:, 2:]
        state = np.linalg.lstsq(own[:known], left[:known], rcond=None)[0]
        error = own @ state - left
        errors.append([error[min(known + int(ahead / STEP_S / THIN), len(error) - 1)] for ahead in ahead_s])
    return np.array(errors)


def _windows(track: Track, tilt: TiltModel, k_x: float):
    """Per window: place responses to 1 px/s^2 per degree of tilt, to a constant push, to the start place and speed."""
    samples = int(WINDOW_S / STEP_S)
    tilts = tilt_of_sticks(track, tilt)
    for start in range(0, len(tilts) - samples + 1, samples):
        push = np.stack([tilts[start:start + samples], np.ones(samples)], axis=1)
        response = np.column_stack([place_response(push, k_x), np.ones(samples), speed_response(samples, k_x)])
        yield response[::THIN], track.place_px[start:start + samples][::THIN]


def _robust(rows: np.ndarray, targets: np.ndarray, trusted: float) -> tuple[np.ndarray, float]:
    weights = np.ones(len(targets))
    for _ in range(8):
        gains = np.linalg.lstsq(rows * np.sqrt(weights)[:, None], targets * np.sqrt(weights), rcond=None)[0]
        error = np.abs(targets - rows @ gains)
        weights = np.where(error < trusted, 1.0, trusted / np.maximum(error, 1e-9))
    cost = np.where(error < trusted, error ** 2 / 2, trusted * (error - trusted / 2)).sum()
    return gains, float(cost)
