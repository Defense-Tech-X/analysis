"""The camera pose of plant/estimate/Camera.cpp, solved from patches: the same geometry, other points."""
import numpy as np

# As kCamera in plant/estimate/Camera.hpp.
FOCAL_PX = 113.3
UPTILT_DEG = 35.0
CENTER = np.array([160.0 - 0.75, 100.0 - 0.95])
CHANNELS = ("height", "sideways", "forward", "roll", "pitch", "yaw")
ALL_CHANNELS = tuple(range(len(CHANNELS)))
TILTS = (3, 4)
TRUSTED_ERROR_PX = 0.2
ROUNDS = 40


def level_rays(places: np.ndarray, motion: np.ndarray) -> np.ndarray:
    """Directions, in the axes of the level drone, of what is seen at the places after the motion."""
    return np.column_stack([(places - CENTER) / FOCAL_PX, np.ones(len(places))]) @ _to_camera(motion)


def inverse_depths(rays: np.ndarray, origin: np.ndarray, seen: np.ndarray, motions: np.ndarray) -> np.ndarray:
    """One over the lengths of the rays from the origin, for points seen again (nan: not) after other motions."""
    along, across = np.zeros(len(rays)), np.zeros(len(rays))
    for places, motion in zip(seen, motions):
        turned, shift = _turned(rays, origin, motion)
        slopes = (places - CENTER) / FOCAL_PX
        left = turned[:, :2] - slopes * turned[:, 2:]
        right = shift[:2] - slopes * shift[2]
        along += np.nan_to_num(np.sum(left * right, axis=1))
        across += np.nan_to_num(np.sum(right * right, axis=1))
    return np.maximum(along / np.maximum(across, 1e-9), 0.0)


def project(motion: np.ndarray, rays: np.ndarray, inverse_depth: np.ndarray, origin: np.ndarray) -> np.ndarray:
    """Places of the points after the motion (CHANNELS: px, px, px, degrees x3)."""
    turned, shift = _turned(rays, origin, motion)
    seen = turned - inverse_depth[:, None] * shift
    return CENTER + FOCAL_PX * seen[:, :2] / seen[:, 2:]


def turned_places(places: np.ndarray, motion: np.ndarray, to_tilt_of: np.ndarray) -> np.ndarray:
    """Where a camera tilted another way in the same spot sees what is at the places after the motion."""
    return project(to_tilt_of, level_rays(places, motion), np.zeros(len(places)), to_tilt_of)


def solve(
    rays: np.ndarray, inverse_depth: np.ndarray, origin: np.ndarray, seen: np.ndarray, start: np.ndarray, free: tuple[int, ...] = ALL_CHANNELS
) -> np.ndarray:
    """The motion that explains the places best; channels that are not free stay as they are."""
    motion = np.array(start, float)
    known = ~np.isnan(seen[:, 0])
    rays, inverse_depth, seen = rays[known], inverse_depth[known], seen[known]
    step = 1e-3
    for _ in range(3):
        expected = project(motion, rays, inverse_depth, origin)
        error = seen - expected
        slopes = np.stack(
            [(project(motion + step * np.eye(len(CHANNELS))[axis], rays, inverse_depth, origin) - expected) / step for axis in free], axis=2
        ).reshape(-1, len(free))
        size = np.hypot(error[:, 0], error[:, 1])
        weight = np.sqrt(np.repeat(np.where(size < TRUSTED_ERROR_PX, 1.0, TRUSTED_ERROR_PX / np.maximum(size, 1e-9)), 2))
        motion[list(free)] += np.linalg.lstsq(slopes * weight[:, None], error.reshape(-1) * weight, rcond=None)[0]
    return motion


def solve_together(rays: np.ndarray, origin: np.ndarray, on_ground: np.ndarray, seen: np.ndarray, starts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The motions of all the pictures and the depths of the points that explain the places best.

    The drone rests at the place of the takeoff with a small tilt of its own, which is solved too."""
    resting, motions = np.zeros(len(CHANNELS)), np.array(starts, float)
    for _ in range(ROUNDS):
        depths = inverse_depths(rays, origin, np.concatenate([on_ground[None], seen]), np.concatenate([resting[None], motions]))
        resting = solve(rays, depths, origin, on_ground, resting, free=TILTS)
        motions = np.array([solve(rays, depths, origin, places, motion) for places, motion in zip(seen, motions)])
    return motions, depths


def error_px(motion: np.ndarray, rays: np.ndarray, inverse_depth: np.ndarray, origin: np.ndarray, seen: np.ndarray) -> float:
    """The median distance of the places from where the motion puts the points."""
    return float(np.nanmedian(np.hypot(*(seen - project(motion, rays, inverse_depth, origin)).T)))


def _turned(rays: np.ndarray, origin: np.ndarray, motion: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The rays and the way from the origin in the axes of the camera after the motion."""
    turn = _to_camera(motion)
    height, sideways, forward = (motion - origin)[:3]
    return rays @ turn.T, turn @ np.array([sideways, -height, forward])


def _to_camera(motion: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = motion[3:]
    return _nose_down(-UPTILT_DEG) @ _roll(roll) @ _nose_down(pitch) @ _turn_right(yaw)


def _roll(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, s, 0], [-s, c, 0], [0, 0, 1]])


def _nose_down(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _turn_right(degrees: float) -> np.ndarray:
    c, s = np.cos(np.radians(degrees)), np.sin(np.radians(degrees))
    return np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])
