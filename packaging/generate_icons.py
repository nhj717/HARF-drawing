#!/usr/bin/env python3
"""Generate multi-resolution app icons for HARF-Drawing packaging.

Converts ``reference/logo.png`` into a square-padded RGBA source and
writes, into ``--out-dir`` (default ``packaging/build``):

- ``harf_drawing.ico`` — Windows executable + Inno Setup installer icon
  (16/24/32/48/64/128/256 px).
- ``harf_drawing.icns`` — macOS ``.app`` bundle icon
  (16/32/128/256/512/1024 px).

Pure Pillow (no ImageMagick / ``iconutil`` required).  Usage:

    uv run python packaging/generate_icons.py [--out-dir DIR]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
SOURCE_IMAGE = REPO_ROOT / "reference" / "logo.png"
SOURCE_PNG = SOURCE_IMAGE
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "build"

ICO_SIZES = (16, 24, 32, 48, 64, 128, 256)
ICNS_SIZES = (16, 32, 128, 256, 512, 1024)


def load_square_source(source: Path = SOURCE_IMAGE) -> Image.Image:
    """Load the logo, converted to RGBA and centered on a square canvas."""
    logo = Image.open(source).convert("RGBA")
    side = max(logo.size)
    canvas = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    canvas.paste(
        logo, ((side - logo.width) // 2, (side - logo.height) // 2), logo
    )
    return canvas


def generate_icons(
    out_dir: Path, source: Path = SOURCE_IMAGE
) -> tuple[Path, Path]:
    """Write ``harf_drawing.ico`` and ``harf_drawing.icns`` to ``out_dir``."""
    if not source.is_file():
        raise FileNotFoundError(f"icon source not found: {source}")
    out_dir.mkdir(parents=True, exist_ok=True)
    base = load_square_source(source)

    ico_path = out_dir / "harf_drawing.ico"
    # ``bitmap_format="bmp"`` embeds classic BMP frames (not PNG frames)
    # so legacy Windows shell / Explorer icon caches render every size.
    base.save(
        ico_path,
        format="ICO",
        sizes=[(s, s) for s in ICO_SIZES],
        bitmap_format="bmp",
    )

    icns_path = out_dir / "harf_drawing.icns"
    variants = [base.resize((s, s), Image.Resampling.LANCZOS) for s in ICNS_SIZES]
    variants[0].save(icns_path, format="ICNS", append_images=variants[1:])
    return ico_path, icns_path


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="generate_icons",
        description=(
            "Generate the multi-size .ico (Windows) and .icns (macOS) "
            "application icons from reference/logo.png."
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help=f"output directory (default: {DEFAULT_OUT_DIR})",
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=SOURCE_IMAGE,
        help=f"source logo image (default: {SOURCE_IMAGE})",
    )
    args = parser.parse_args(argv)
    ico_path, icns_path = generate_icons(args.out_dir, args.source)
    print(f"wrote {ico_path} ({ico_path.stat().st_size} bytes)")
    print(f"wrote {icns_path} ({icns_path.stat().st_size} bytes)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
