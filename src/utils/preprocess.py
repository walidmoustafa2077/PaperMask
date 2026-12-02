"""Letterbox preprocessing shared by training, evaluation and the tools.

The model was trained on square frames, but phone photos are anything from
1:1 to 1:2.3. Squashing them into a square stretches the page and moves the
corners to places the model has never seen; centre-cropping throws away up to
half the photo. Letterboxing keeps the geometry: the photo is scaled down
until it fits and the leftover strip is filled with a flat grey.

Every consumer must use these functions so the geometry cannot drift:
`PaperCornerDataset`, `refine_corners.py`, the framing materialiser and
(eventually) the .NET side.
"""

from typing import Tuple

import cv2
import numpy as np

from src.utils.size import size_wh

# Flat grey, the same value OpenCV's resize border uses by convention.
PAD_VALUE = 114


def letterbox(img: np.ndarray, size: int | tuple[int, int],
              pad_value: int = PAD_VALUE
              ) -> Tuple[np.ndarray, float, float, float]:
    """Scale ``img`` to fit ``size`` and pad the rest.

    ``size`` may be an int (square, legacy) or ``(width, height)``.  Returns
    ``(out, scale, pad_x, pad_y)`` where a pixel ``(x, y)`` in ``img`` maps to
    ``(x * scale + pad_x, y * scale + pad_y)`` in ``out``.
    """
    out_w, out_h = size_wh(size)
    h, w = img.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError("empty image")
    scale = min(out_w / w, out_h / h)
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    # Recompute the scale from the rounded size so the mapping stays exact.
    scale_w = new_w / w
    scale_h = new_h / h
    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
    out = np.full((out_h, out_w, img.shape[2]), pad_value, dtype=img.dtype) \
        if img.ndim == 3 else np.full((out_h, out_w), pad_value, dtype=img.dtype)
    pad_x = (out_w - new_w) // 2
    pad_y = (out_h - new_h) // 2
    out[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized
    return out, (scale_w + scale_h) / 2.0, float(pad_x), float(pad_y)


def letterbox_points(pts: np.ndarray, scale: float, pad_x: float, pad_y: float) -> np.ndarray:
    """Map points from the source frame into the letterboxed frame."""
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    return pts * scale + np.array([pad_x, pad_y], np.float32)


def unletterbox_points(pts: np.ndarray, scale: float, pad_x: float, pad_y: float) -> np.ndarray:
    """Inverse of :func:`letterbox_points`: back to original pixel coordinates."""
    pts = np.asarray(pts, np.float32).reshape(-1, 2)
    return (pts - np.array([pad_x, pad_y], np.float32)) / scale


def is_square(img: np.ndarray) -> bool:
    h, w = img.shape[:2]
    return h == w
