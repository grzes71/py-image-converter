"""Opt-in conversion against the measured PAL hardware palette (``palette_table=pal``)."""

from __future__ import annotations

from pathlib import Path

import pytest

from atari_image_converter import atari_palette, pipeline
from atari_image_converter.atari_match import PAL_RGB
from atari_image_converter.hardware_colors import pixel_colors, resolved_registers
from atari_image_converter.main import main
from atari_image_converter.types import ConversionConfig, PaletteMethod, PaletteTable

REFERENCE = Path(__file__).parent / "fixtures" / "reference.png"


def test_pal_indices_are_offset_hardware_bytes() -> None:
    assert atari_palette.get_color(256 + 0x3A).rgb == PAL_RGB[0x3A]
    assert atari_palette.get_color(0x3A).rgb == atari_palette.PALETTE[0x3A].rgb  # legacy unchanged


@pytest.mark.parametrize("method", list(PaletteMethod))
def test_pal_conversion_uses_only_pal_colours_and_exact_registers(method: PaletteMethod) -> None:
    config = ConversionConfig(palette=method, palette_table=PaletteTable.PAL)
    result = pipeline.convert_image(REFERENCE, config)

    assert all(256 <= index < 512 for index in result.palette_indices)
    assert result.palette_indices[0] == 256  # background_index 0 -> hardware $00
    registers = resolved_registers(result, config, "E")
    shown = list(pixel_colors(registers, "E"))
    assert shown == [index - 256 for index in result.palette_indices]


def test_palette_table_round_trips_and_is_omitted_by_default() -> None:
    assert "palette_table" not in ConversionConfig().to_dict()
    data = ConversionConfig(palette_table=PaletteTable.PAL).to_dict()
    assert data["palette_table"] == "pal"
    assert ConversionConfig.from_dict(data).palette_table is PaletteTable.PAL


def test_cli_palette_table_flag(tmp_path: Path) -> None:
    import json

    config = tmp_path / "c.json"
    argv = [str(REFERENCE), str(tmp_path / "s.bin"), "--palette-table", "pal"]
    assert main([*argv, "--save-config", str(config)]) == 0
    assert json.loads(config.read_text())["palette_table"] == "pal"
