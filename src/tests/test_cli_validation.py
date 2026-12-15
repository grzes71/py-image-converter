"""CLI: the ANTIC mode reaches the main XEX output, and bad settings fail with a message."""

from __future__ import annotations

from pathlib import Path

import pytest

from atari_image_converter.main import main

REFERENCE = (Path(__file__).parent / "fixtures" / "reference.png").as_posix()


def _segments(data: bytes) -> list[tuple[int, bytes]]:
    assert data[:2] == b"\xff\xff"
    pos, out = 2, []
    while pos < len(data):
        start = data[pos] | (data[pos + 1] << 8)
        end = data[pos + 2] | (data[pos + 3] << 8)
        pos += 4
        out.append((start, data[pos : pos + end - start + 1]))
        pos += end - start + 1
    return out


def test_antic_mode_applies_to_the_main_xex_output(tmp_path: Path) -> None:
    out = tmp_path / "screen.xex"
    argv = [REFERENCE, str(out), "-m", "F", "--width", "320", "--colors", "2", "--dither", "none"]
    assert main(argv) == 0
    dlist = dict(_segments(out.read_bytes()))[0x3E00]
    assert dlist[3] == 0x4F  # LMS + ANTIC mode F, not mode E (0x4E)


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--colors", "1"], "colors must be between 2 and 256"),
        (["--colors", "8"], "BIN export in ANTIC E holds at most 4 colours"),
        (["--width", "0"], "width must be >= 1"),
        (["--width", "161"], "BIN export needs a 160x192, 160x190 (ANTIC E)"),
        (["--background-index", "300"], "background_index must be between 0 and 255"),
    ],
)
def test_bad_settings_fail_before_converting(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], args: list[str], message: str
) -> None:
    out = tmp_path / "screen.bin"
    assert main([REFERENCE, str(out), *args]) == 2
    assert message in capsys.readouterr().err
    assert not out.exists()


def test_xex_mode_needs_a_matching_screen(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([REFERENCE, str(tmp_path / "s.xex"), "-m", "F"]) == 2
    err = capsys.readouterr().err
    assert "ANTIC F shows at most 2 colours" in err
    assert "320-pixel wide screen" in err


def test_save_config_is_not_written_for_a_missing_input(tmp_path: Path) -> None:
    config = tmp_path / "settings.json"
    argv = [str(tmp_path / "missing.png"), str(tmp_path / "s.bin"), "--save-config", str(config)]
    assert main(argv) == 1
    assert not config.exists()


def test_flags_next_to_config_override_the_file(tmp_path: Path) -> None:
    import json

    config = tmp_path / "settings.json"
    assert main([REFERENCE, str(tmp_path / "a.bin"), "--save-config", str(config)]) == 0
    out = tmp_path / "b.png"
    argv = [REFERENCE, str(out), "--config", str(config), "--export", "png", "--dither", "bayer4"]
    assert main(argv) == 0
    assert out.exists()
    assert json.loads(config.read_text())["dither"] == "floyd"  # the file itself is unchanged


@pytest.mark.parametrize(
    ("value", "message"),
    [("0x00,0x100", "not a colour byte"), ("1,2,3,4,5,6", "at most 5 values")],
)
def test_bad_atari_colors_are_rejected(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], value: str, message: str
) -> None:
    assert main([REFERENCE, str(tmp_path / "s.bin"), "--atari-colors", value]) == 1
    assert message in capsys.readouterr().err


def test_short_atari_colors_warn(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([REFERENCE, str(tmp_path / "s.xex"), "--atari-colors", "0x00,0x04"]) == 0
    assert "COLOR2-COLOR4 are set to $00" in capsys.readouterr().err


@pytest.mark.parametrize(("target", "lms"), [("F", 0x4F), ("D", 0x4D), ("E", 0x4E)])
def test_target_sets_size_colours_and_mode(tmp_path: Path, target: str, lms: int) -> None:
    out = tmp_path / "s.xex"
    assert main([REFERENCE, str(out), "--target", target, "--dither", "none"]) == 0
    dlist = dict(_segments(out.read_bytes()))[0x3E00]
    assert dlist[3] == lms


def test_target_and_explicit_size_conflict(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main([REFERENCE, str(tmp_path / "s.xex"), "-t", "F", "--width", "100"]) == 2
    assert "either --target or --width/--height" in capsys.readouterr().err


def test_aspect_flag_reaches_the_conversion(tmp_path: Path) -> None:
    import json

    config = tmp_path / "c.json"
    argv = [REFERENCE, str(tmp_path / "s.bin"), "--aspect", "fit", "--save-config", str(config)]
    assert main(argv) == 0
    assert json.loads(config.read_text())["aspect"] == "fit"
