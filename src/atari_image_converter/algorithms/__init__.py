"""Dithering algorithm implementations."""

from atari_image_converter.algorithms.atkinson import Atkinson
from atari_image_converter.algorithms.bayer2 import Bayer2
from atari_image_converter.algorithms.bayer2v2 import Bayer2v2
from atari_image_converter.algorithms.bayer2x4 import Bayer2x4
from atari_image_converter.algorithms.bayer4 import Bayer4
from atari_image_converter.algorithms.bayer8 import Bayer8
from atari_image_converter.algorithms.burkes import Burkes
from atari_image_converter.algorithms.diagonal import Diagonal
from atari_image_converter.algorithms.false_floyd import FalseFloydSteinberg
from atari_image_converter.algorithms.floyd import FloydSteinberg
from atari_image_converter.algorithms.jarvis import Jarvis
from atari_image_converter.algorithms.non_rectangular8 import NonRectangular8
from atari_image_converter.algorithms.sierra import Sierra
from atari_image_converter.algorithms.sierra_lite import SierraLite
from atari_image_converter.algorithms.stucki import Stucki
from atari_image_converter.algorithms.two_row_sierra import TwoRowSierra

__all__ = [
    "Atkinson",
    "Bayer2",
    "Bayer2v2",
    "Bayer2x4",
    "Bayer4",
    "Bayer8",
    "Burkes",
    "Diagonal",
    "FalseFloydSteinberg",
    "FloydSteinberg",
    "Jarvis",
    "NonRectangular8",
    "Sierra",
    "SierraLite",
    "Stucki",
    "TwoRowSierra",
]
