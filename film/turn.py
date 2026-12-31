"""A picture as the camera would have drawn it from the same spot with another tilt."""
import numpy as np
from scipy import ndimage

from film.pose import turned_places


def turn_picture(picture: np.ndarray, motion: np.ndarray, to_tilt_of: np.ndarray) -> np.ndarray:
    rows, columns = np.indices(picture.shape)
    wanted = np.column_stack([columns.ravel(), rows.ravel()]).astype(float)
    x, y = turned_places(wanted, to_tilt_of, motion).T
    return ndimage.map_coordinates(picture, [y, x], order=1, mode="nearest").reshape(picture.shape)
