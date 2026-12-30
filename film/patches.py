"""Finds patches of one picture in another directly, with no tracking in between."""
from pathlib import Path

import numpy as np
from scipy import ndimage

RADIUS = 7
RECOGNISED = 0.8
SETTINGS = Path(__file__).resolve().parents[2] / "vision" / "vision-settings"


def strong_corners(picture: np.ndarray, count: int = 140) -> np.ndarray:
    """Integer places (x, y) of well textured spots clear of the simulator's HUD."""
    across, down = ndimage.sobel(picture, 1), ndimage.sobel(picture, 0)
    xx, yy, xy = (ndimage.gaussian_filter(product, 3) for product in (across * across, down * down, across * down))
    strength = (xx + yy) / 2 - np.sqrt(((xx - yy) / 2) ** 2 + xy * xy)
    edge = RADIUS + 3
    clear = np.zeros(picture.shape, bool)
    clear[edge:-edge, edge:-edge] = True
    for x, y, width, height in _hud_rects():
        margin = RADIUS + 2
        clear[max(0, y - margin):y + height + margin, max(0, x - margin):x + width + margin] = False
    strength[~clear] = 0
    rows, columns = np.nonzero((strength == ndimage.maximum_filter(strength, 9)) & (strength > 0))
    order = np.argsort(-strength[rows, columns])[:count]
    return np.stack([columns[order], rows[order]], axis=1)


def find_patches(
    source: np.ndarray, target: np.ndarray, places: np.ndarray, expected_shift: np.ndarray, reach_x: tuple[int, int], reach_y: tuple[int, int]
) -> np.ndarray:
    """Places of the source patches in the target, sub-pixel; nan where a patch is not recognised.

    Each is looked for around its place moved by the expected shift, from -reach[0] to +reach[1] px."""
    found = np.full((len(places), 2), np.nan)
    for index, ((x, y), shift) in enumerate(zip(places, np.round(expected_shift).astype(int))):
        left, top = max(x + shift[0] - reach_x[0] - RADIUS, 0), max(y + shift[1] - reach_y[0] - RADIUS, 0)
        window = target[top:max(y + shift[1] + reach_y[1] + RADIUS + 1, 0), left:max(x + shift[0] + reach_x[1] + RADIUS + 1, 0)]
        if min(window.shape) < 2 * RADIUS + 4:
            continue
        patch = source[y - RADIUS:y + RADIUS + 1, x - RADIUS:x + RADIUS + 1]
        likeness = _likeness(window, patch)
        row, column = np.unravel_index(likeness.argmax(), likeness.shape)
        inside = 0 < row < likeness.shape[0] - 1 and 0 < column < likeness.shape[1] - 1
        if inside and likeness[row, column] >= RECOGNISED:
            found[index] = (
                left + RADIUS + column + _peak(*likeness[row, column - 1:column + 2]),
                top + RADIUS + row + _peak(*likeness[row - 1:row + 2, column]),
            )
    return found


def _likeness(window: np.ndarray, patch: np.ndarray) -> np.ndarray:
    """Normalized correlation of the patch with every place of the window."""
    centred = patch - patch.mean()
    views = np.lib.stride_tricks.sliding_window_view(window, patch.shape)
    means = views.mean(axis=(2, 3))
    energy = np.maximum((views ** 2).sum(axis=(2, 3)) - means ** 2 * patch.size, 1e-3)
    return np.einsum("ijkl,kl->ij", views, centred) / np.sqrt(energy * max((centred ** 2).sum(), 1e-3))


def _peak(before: float, at: float, after: float) -> float:
    return 0.5 * (before - after) / (before - 2 * at + after)


def _hud_rects() -> list[tuple[int, ...]]:
    lines = SETTINGS.read_text(encoding="utf-8").splitlines()
    return [tuple(int(value) for value in line.split("=", 1)[1].split(",")) for line in lines if line.startswith("hud_rect=")]
