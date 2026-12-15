"""Tests for ANTIC E BIN export."""

import numpy as np

from atari_image_converter.exporters.atari_bin_export import ANTIC_E_BYTES, pack_antic_e, unpack_bin


def test_bin_round_trip() -> None:
    indexed = np.random.default_rng(42).integers(0, 4, (192, 160), dtype=np.uint8)
    packed = pack_antic_e(indexed)
    assert len(packed) == ANTIC_E_BYTES
    restored = unpack_bin(packed)
    np.testing.assert_array_equal(restored, indexed)


def test_pack_specific_pixels() -> None:
    indexed = np.zeros((192, 160), dtype=np.uint8)
    indexed[0, 0] = 3
    indexed[0, 1] = 2
    indexed[0, 2] = 1
    indexed[0, 3] = 0
    packed = pack_antic_e(indexed)
    assert packed[0] == 0b11100100  # pixels 3,2,1,0 MSB first


def test_mode_d_and_f_screens_pack_to_40_bytes_per_line(tmp_path) -> None:
    import numpy as np

    from atari_image_converter.exporters.asm_export import export_asm
    from atari_image_converter.exporters.atari_bin_export import export_bin, pack_screen

    d = np.zeros((96, 160), dtype=np.uint8)
    d[0, :4] = [0, 1, 2, 3]
    mode, data = pack_screen(d)
    assert mode == "D" and len(data) == 96 * 40 and data[0] == 0b00011011

    f = np.zeros((192, 320), dtype=np.uint8)
    f[0, :8] = [1, 0, 1, 1, 0, 0, 0, 1]
    mode, data = pack_screen(f)
    assert mode == "F" and len(data) == 192 * 40 and data[0] == 0b10110001

    export_bin(f, tmp_path / "f.bin")
    assert (tmp_path / "f.bin").read_bytes() == data
    export_asm(f, tmp_path / "f.s")
    assert "ANTIC mode F" in (tmp_path / "f.s").read_text() and "1bpp" in (tmp_path / "f.s").read_text()


def test_mode_f_bin_rejects_a_third_colour() -> None:
    import numpy as np
    import pytest

    from atari_image_converter.exporters.atari_bin_export import pack_screen

    f = np.zeros((192, 320), dtype=np.uint8)
    f[0, 0] = 2
    with pytest.raises(ValueError, match="0-1 for ANTIC F"):
        pack_screen(f)
