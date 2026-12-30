"""The camera pose of plant/estimate/PictureMotion.cpp, solved from patches: the same geometry, other points."""
import numpy as np

# As kCamera in plant/estimate/PictureMotion.hpp.
FOCAL_PX = 114.1
UPTILT = np.radians(35.0)
CHANNELS = ("height", "sideways", "forward", "roll", "pitch", "yaw")
TRUSTED_ERROR_PX = 0.2


def inverse_depths(on_ground: np.ndarray, reference: np.ndarray, height_px: float) -> np.ndarray:
    per_depth = FOCAL_PX * np.cos(UPTILT) + on_ground[:, 1] * np.sin(UPTILT)
    return (reference[:, 1] - on_ground[:, 1]) / (height_px * per_depth)


def project(motion: np.ndarray, reference: np.ndarray, inverse_depth: np.ndarray) -> np.ndarray:
    """Places of the reference points after the motion (CHANNELS: px, px, px, degrees x3)."""
    height, sideways, forward, roll, pitch, yaw = motion
    attitude = _roll(roll) @ _nose_down(pitch) @ _turn_right(yaw)
    to_level, to_camera = _nose_down(np.degrees(UPTILT)), _nose_down(-np.degrees(UPTILT))
    rays = np.column_stack([reference / FOCAL_PX, np.ones(len(reference))])
    seen = rays @ (to_camera @ attitude @ to_level).T
    seen -= inverse_depth[:, None] * (to_camera @ attitude @ np.array([sideways, -height, forward]))
    return FOCAL_PX * seen[:, :2] / seen[:, 2:]


def solve(reference: np.ndarray, inverse_depth: np.ndarray, seen: np.ndarray, start: np.ndarray) -> tuple[np.ndarray, float]:
    """The motion that explains the places best and the median error it leaves, px."""
    motion = np.array(start, float)
    step = 1e-3
    for _ in range(25):
        expected = project(motion, reference, inverse_depth)
        error = seen - expected
        slopes = np.stack(
            [(project(motion + step * axis, reference, inverse_depth) - expected) / step for axis in np.eye(len(CHANNELS))], axis=2
        ).reshape(-1, len(CHANNELS))
        size = np.hypot(error[:, 0], error[:, 1])
        weight = np.repeat(np.where(size < TRUSTED_ERROR_PX, 1.0, TRUSTED_ERROR_PX / np.maximum(size, 1e-9)), 2)
        motion += np.linalg.lstsq(slopes * np.sqrt(weight)[:, None], error.reshape(-1) * np.sqrt(weight), rcond=None)[0]
    return motion, float(np.median(size))


def _roll(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def _nose_down(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _turn_right(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
