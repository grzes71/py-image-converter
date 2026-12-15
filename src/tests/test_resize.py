"""Tests for resize module."""

import numpy as np

from atari_image_converter.resize import resize_bilinear, resize_image, resize_lanczos, resize_nearest
from atari_image_converter.types import ResizeMethod


def _make_gradient(width: int, height: int) -> np.ndarray:
    row = np.linspace(0, 255, width, dtype=np.uint8)
    return np.tile(row, (height, 1))[:, :, np.newaxis].repeat(3, axis=2)


def test_resize_nearest_dimensions() -> None:
    img = _make_gradient(100, 50)
    result = resize_nearest(img, 160, 192)
    assert result.shape == (192, 160, 3)


def test_resize_lanczos_dimensions() -> None:
    img = _make_gradient(100, 50)
    result = resize_lanczos(img, 160, 192)
    assert result.shape == (192, 160, 3)


def test_resize_registry() -> None:
    img = _make_gradient(20, 20)
    result = resize_image(img, 10, 10, ResizeMethod.BILINEAR)
    assert result.shape == (10, 10, 3)


def test_rounding_ignores_floating_point_noise_on_ties() -> None:
    """A .5 tie off by one ulp (BLAS-dependent) must round like the exact tie on every platform."""
    from atari_image_converter.resize import _to_uint8

    exact = np.array([[[126.5, 127.5, 0.0]]])
    noisy_up = exact + 1e-12
    noisy_down = exact - 1e-12
    expected = np.array([[[126, 128, 0]]], dtype=np.uint8)  # round half to even
    np.testing.assert_array_equal(_to_uint8(exact), expected)
    np.testing.assert_array_equal(_to_uint8(noisy_up), expected)
    np.testing.assert_array_equal(_to_uint8(noisy_down), expected)
