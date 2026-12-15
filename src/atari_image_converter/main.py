"""CLI entry point."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from atari_image_converter.config import load_config, save_config, validate_config
from atari_image_converter.exporters.atari_bin_export import SCREEN_MODES
from atari_image_converter.exporters.xex_export import export_xex
from atari_image_converter.hardware_colors import resolve_antic_mode, resolved_registers
from atari_image_converter.pipeline import run_conversion
from atari_image_converter.types import (
    AspectMode,
    PaletteTable,
    ConversionConfig,
    DitherMethod,
    ExportFormat,
    PaletteMethod,
    QuantizerMethod,
    ResizeMethod,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Convert images to Atari 8-bit graphics (ANTIC mode E)",
    )
    parser.add_argument("input", help="Input image path (PNG/BMP/GIF/JPG)")
    parser.add_argument("output", help="Output path (extension determines format if --export not set)")
    parser.add_argument("--width", type=int, default=160, help="Output width (default: 160)")
    parser.add_argument("--height", type=int, default=192, help="Output height (default: 192)")
    parser.add_argument("--mode", default="ANTIC_E", help="Atari mode (default: ANTIC_E)")
    parser.add_argument(
        "-x",
        "--xex",
        help="Explicit output path for Atari executable preview (.xex)",
    )
    parser.add_argument(
        "-m",
        "--antic-mode",
        choices=["D", "E", "F", "7", "15", "8"],
        help="ANTIC mode for XEX preview (D/E/F or BASIC equivalents 7/15/8)",
    )
    parser.add_argument(
        "--palette",
        choices=[p.value for p in PaletteMethod],
        default="popularity",
        help="Palette selection algorithm",
    )
    parser.add_argument(
        "--palette-table",
        choices=[t.value for t in PaletteTable],
        default=PaletteTable.LEGACY.value,
        help=(
            "Colours to convert against: legacy (the historical approximation, default) or pal "
            "(the measured PAL hardware palette, so the result matches what the Atari shows)"
        ),
    )
    parser.add_argument("--colors", type=int, default=4, help="Number of colors (default: 4)")
    parser.add_argument(
        "--dither",
        choices=[d.value for d in DitherMethod],
        default="floyd",
        help="Dithering algorithm",
    )
    parser.add_argument(
        "--quantizer",
        choices=[q.value for q in QuantizerMethod],
        default="nearest",
        help="Quantization method",
    )
    parser.add_argument(
        "--resize",
        choices=[r.value for r in ResizeMethod],
        default="lanczos",
        help="Resize method",
    )
    parser.add_argument("--sharpen", action="store_true", help="Apply unsharp mask")
    parser.add_argument("--sharpen-strength", type=float, default=1.0, help="Sharpen strength")
    parser.add_argument("--background-index", type=int, default=0, help="Background Atari color index")
    parser.add_argument("--preview", action="store_true", help="Generate preview images")
    parser.add_argument("--metrics", action="store_true", help="Print quality metrics")
    parser.add_argument(
        "--export",
        action="append",
        choices=[e.value for e in ExportFormat],
        help="Export format (repeat for multiple, e.g. --export asm --export xex; default: inferred from output extension)",
    )
    parser.add_argument("--config", help="Load settings from JSON config file")
    parser.add_argument("--save-config", help="Save current settings to JSON file")
    parser.add_argument(
        "--atari-colors",
        type=str,
        default=None,
        help=(
            "Override COLOR0-COLOR4 (COLPF0, COLPF1, COLPF2, COLPF3, COLBK) in XEX/ASM output "
            "(comma-separated hex, e.g. 0x00,0x04,0x0a,0x0e); without it the registers follow "
            "the converted palette"
        ),

    )
    parser.add_argument(
        "-t",
        "--target",
        choices=sorted(TARGETS),
        help=(
            "Atari screen preset: sets the size, the ANTIC mode for XEX and caps the colours "
            "(E = 160x192, E190 = 160x190, D = 160x96, F = 320x192 with 2 colours)"
        ),
    )
    parser.add_argument(
        "--aspect",
        choices=[a.value for a in AspectMode],
        default=AspectMode.DISABLED.value,
        help="PAL pixel aspect correction: disabled (stretch), fit (letterbox) or crop",
    )
    parser.add_argument(
        "--pixel-aspect",
        type=float,
        default=None,
        help="Explicit pixel aspect (width/height of one pixel) for sizes without a known geometry",
    )
    parser.add_argument(
        "--label-name",
        type=str,
        default=None,
        help="Override the ASM label prefix (default: SCREEN_<INPUT_STEM>, e.g. SCREEN_ROBOT)",
    )
    return parser


def _infer_export_format(output: Path) -> ExportFormat:
    ext_map = {
        ".png": ExportFormat.PNG,
        ".bin": ExportFormat.BIN,
        ".s": ExportFormat.ASM,
        ".asm": ExportFormat.ASM,
        ".dta": ExportFormat.DTA,
        ".xex": ExportFormat.XEX,
    }
    return ext_map.get(output.suffix.lower(), ExportFormat.BIN)


def _parse_atari_colors(raw: str | None) -> list[int] | None:
    """Parse a comma-separated hex color string like '0x00,0x04,0x0a,0x0e'."""
    if raw is None:
        return None
    colors: list[int] = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            raise ValueError("Empty color value in --atari-colors")
        value = int(token, 16)
        if not 0 <= value <= 0xFF:
            raise ValueError(f"{token} is not a colour byte ($00-$FF)")
        colors.append(value)
    if not colors:
        raise ValueError("--atari-colors requires at least one value")
    if len(colors) > 5:
        raise ValueError(f"expected at most 5 values (COLOR0-COLOR4), got {len(colors)}")
    return colors


_XEX_SCREENS = {"D": (160, 96), "E": (160, 192), "F": (320, 192)}
"""Width and maximum line count of the standard-width screen the XEX viewer displays."""
_SCREEN_FORMATS = (ExportFormat.BIN, ExportFormat.ASM, ExportFormat.DTA)


def _cli_problems(
    config: ConversionConfig,
    antic_mode: str | None,
    xex_path: str | None,
) -> list[str]:
    """Settings that would make the conversion or an export fail, found before any work is done."""
    problems = validate_config(config)
    if problems:
        return problems

    formats = config.export_formats or [ExportFormat.BIN]
    screen = [fmt.value.upper() for fmt in formats if fmt in _SCREEN_FORMATS]
    if screen:
        names = "/".join(screen)
        screen = SCREEN_MODES.get((config.width, config.height))
        if screen is None:
            problems.append(
                f"{names} export needs a 160x192, 160x190 (ANTIC E), 160x96 (D) or 320x192 (F) "
                f"screen, got {config.width}x{config.height}; use --export png for other sizes"
            )
        elif config.colors > (limit := 1 << screen[1]):
            problems.append(
                f"{names} export in ANTIC {screen[0]} holds at most {limit} colours "
                f"(got --colors {config.colors})"
            )

    if ExportFormat.XEX in formats or xex_path:
        try:
            mode = resolve_antic_mode(antic_mode, config.width, config.height)
        except ValueError as exc:
            problems.append(str(exc))
        else:
            limit = 2 if mode == "F" else 4
            if config.colors > limit:
                problems.append(
                    f"ANTIC {mode} shows at most {limit} colours (got --colors {config.colors})"
                )
            width, max_lines = _XEX_SCREENS[mode]
            if config.width != width or config.height > max_lines:
                problems.append(
                    f"ANTIC {mode} XEX needs a {width}-pixel wide screen of at most {max_lines} "
                    f"lines, got {config.width}x{config.height}"
                )
    return problems


TARGETS: dict[str, tuple[int, int, int, str]] = {
    "E": (160, 192, 4, "E"),
    "E190": (160, 190, 4, "E"),
    "D": (160, 96, 4, "D"),
    "F": (320, 192, 2, "F"),
}
"""``--target`` presets: width, height, colour limit and ANTIC mode (same as the GUI's targets)."""


_CONFIG_FLAGS: dict[str, type] = {
    "width": int,
    "height": int,
    "palette": PaletteMethod,
    "colors": int,
    "dither": DitherMethod,
    "quantizer": QuantizerMethod,
    "resize": ResizeMethod,
    "sharpen": bool,
    "sharpen_strength": float,
    "background_index": int,
    "preview": bool,
    "metrics": bool,
    "aspect": AspectMode,
    "palette_table": PaletteTable,
    "pixel_aspect": float,
}
"""CLI options that are also ``ConversionConfig`` fields, with the type the field holds."""


def _apply_explicit_flags(
    config: ConversionConfig,
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    """Let flags given next to ``--config`` override the file.

    A flag counts as given when its value differs from the parser default; a flag repeated with its
    default value changes nothing either way. ``--export`` overrides the file's formats.
    """
    for name, kind in _CONFIG_FLAGS.items():
        value = getattr(args, name)
        if value != parser.get_default(name):
            setattr(config, name, kind(value))
    if args.export:
        config.export_formats = [ExportFormat(e) for e in args.export]


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    atari_colors = None
    if args.atari_colors is not None:
        try:
            atari_colors = _parse_atari_colors(args.atari_colors)
        except ValueError as exc:
            print(f"Error parsing --atari-colors: {exc}", file=sys.stderr)
            return 1
        if len(atari_colors) < 5:
            missing = (
                "COLOR4 is"
                if len(atari_colors) == 4
                else f"COLOR{len(atari_colors)}-COLOR4 are"
            )
            print(
                f"Warning: --atari-colors has {len(atari_colors)} of 5 values; {missing} set to $00",
                file=sys.stderr,
            )

    if args.config:
        config = load_config(args.config)
        _apply_explicit_flags(config, args, parser)
        if atari_colors is not None:
            config.atari_colors = atari_colors
    else:
        export_formats = [ExportFormat(e) for e in args.export] if args.export else None
        if export_formats is None:
            export_formats = [_infer_export_format(Path(args.output))]

        config = ConversionConfig(
            width=args.width,
            height=args.height,
            palette=PaletteMethod(args.palette),
            colors=args.colors,
            dither=DitherMethod(args.dither),
            quantizer=QuantizerMethod(args.quantizer),
            resize=ResizeMethod(args.resize),
            sharpen=args.sharpen,
            sharpen_strength=args.sharpen_strength,
            background_index=args.background_index,
            preview=args.preview,
            metrics=args.metrics,
            export_formats=export_formats,
            atari_colors=atari_colors,
            palette_table=PaletteTable(args.palette_table),
            aspect=AspectMode(args.aspect),
            pixel_aspect=args.pixel_aspect,
        )

    if args.target:
        if args.width != parser.get_default("width") or args.height != parser.get_default("height"):
            print("Error: use either --target or --width/--height", file=sys.stderr)
            return 2
        width, height, max_colors, mode = TARGETS[args.target]
        config.width, config.height = width, height
        config.colors = min(config.colors, max_colors)
        if args.antic_mode is None:
            args.antic_mode = mode

    problems = _cli_problems(config, args.antic_mode, args.xex)
    if problems:
        for problem in problems:
            print(f"Error: {problem}", file=sys.stderr)
        return 2

    input_path = Path(args.input)
    if not input_path.exists():
        print(f"Error: input file not found: {input_path}", file=sys.stderr)
        return 1

    if args.save_config:
        save_config(config, args.save_config)

    if args.label_name is not None:
        config.label_name = args.label_name
    elif config.label_name is None:
        config.label_name = f"SCREEN_{input_path.stem.upper()}"

    try:
        result = run_conversion(input_path, args.output, config, antic_mode=args.antic_mode)

        if args.xex:
            export_xex(
                result.indexed,
                args.xex,
                palette_indices=result.palette_indices,
                antic_mode=args.antic_mode,
                # `--atari-colors` wins; without it the registers follow the converted palette.
                atari_colors=resolved_registers(result, config, args.antic_mode),
            )
    except (ValueError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
