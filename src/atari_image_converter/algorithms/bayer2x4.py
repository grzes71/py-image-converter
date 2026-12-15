"""Bayer 2x4 ordered dithering (from dither-lab).

A 2-column x 4-row Bayer-derived threshold matrix.
Thresholds are normalized to 0-1 range from the original 0-255.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from atari_image_converter.algorithms.base import DitherAlgorithm, find_nearest
from atari_image_converter.types import EdgeMask, RGBImage

_MATRIX = np.array(
    [
        [28, 113],
        [141, 226],
        [85, 56],
        [198, 170],
    ],
    dtype=np.float64,
) / 255.0


class Bayer2x4(DitherAlgorithm):
    """Bayer 2x4 — 2-column, 4-row ordered dithering matrix."""

    name = "atari_bayer2x4"

    def apply(
        self,
        image: RGBImage,
        palette_rgb: NDArray[np.uint8],
        edge_mask: EdgeMask | None = None,
    ) -> NDArray[np.uint8]:
        h, w = image.shape[:2]
        working = image.astype(np.float64).copy()
        palette = palette_rgb.astype(np.float64)
        result = np.zeros((h, w), dtype=np.uint8)
        mh, mw = _MATRIX.shape

        for y in range(h):
            for x in range(w):
                threshold = (_MATRIX[y % mh, x % mw] - 0.5) * 64
                adjusted = working[y, x] + threshold
                idx = find_nearest(adjusted, palette)
                result[y, x] = idx
                working[y, x] = palette[idx]

        return result
