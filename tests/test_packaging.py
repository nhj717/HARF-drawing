"""Packaging tests: frozen resource resolution, ``--self-check``, icons.

Covers the PyInstaller packaging contracts:

- ``app.main_window`` resolves bundled assets from ``sys._MEIPASS`` when
  ``sys.frozen`` is set and from the repo root when unfrozen.
- ``app.main --self-check`` returns ``0`` cleanly (no Qt event loop).
- ``packaging/generate_icons.py`` produces valid non-empty ``.ico`` and
  ``.icns`` files from ``reference/logo.png``.
"""

from __future__ import annotations

import importlib
import struct
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_resource_root_unfrozen_anchors_to_repo_root() -> None:
    from app import main_window as mw
    from app import updater

    assert mw._resource_root() == REPO_ROOT
    # Zero duplication: MainWindow delegates to the canonical updater
    # implementation (same function object).
    assert mw._resource_root is updater.resource_root
    assert mw._LOGO_PATH == REPO_ROOT / "reference" / "logo.png"
    assert mw._GITHUB_ICON_PATH == REPO_ROOT / "reference" / "github-mark.png"
    assert mw._LOGO_PATH.is_file()
    assert mw._GITHUB_ICON_PATH.is_file()


def test_get_resource_path_frozen_uses_meipass(tmp_path: Path) -> None:
    from app import main_window as mw

    fake_meipass = tmp_path / "_MEIPASS"
    (fake_meipass / "reference").mkdir(parents=True)
    (fake_meipass / "reference" / "logo.png").write_bytes(b"logo")
    (fake_meipass / "reference" / "github-mark.png").write_bytes(b"mark")
    sys.frozen = True
    sys._MEIPASS = str(fake_meipass)
    try:
        assert mw._resource_root() == fake_meipass
        assert (
            mw.get_resource_path("reference/logo.png")
            == fake_meipass / "reference" / "logo.png"
        )
        # Module-level constants follow the *current* environment.
        reloaded = importlib.reload(mw)
        assert reloaded._REPO_ROOT == fake_meipass
        assert reloaded._LOGO_PATH == fake_meipass / "reference" / "logo.png"
        assert (
            reloaded._GITHUB_ICON_PATH
            == fake_meipass / "reference" / "github-mark.png"
        )
    finally:
        del sys._MEIPASS
        del sys.frozen
        importlib.reload(mw)


def test_resource_root_frozen_without_meipass_falls_back_to_exe_dir(
    monkeypatch,
) -> None:
    from app import main_window as mw

    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.delattr(sys, "_MEIPASS", raising=False)
    assert mw._resource_root() == Path(sys.executable).resolve().parent


def test_self_check_in_process_returns_zero() -> None:
    from app import main

    assert main.main(["--self-check"]) == 0


def test_self_check_cli_subprocess_returns_zero() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "app.main", "--self-check"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "self-check OK" in result.stdout


def test_self_check_config_flag_still_parsed() -> None:
    from app import main

    args = main._parse_args(["--config", "some.json"])
    assert args.config == "some.json"
    assert not args.self_check
    args = main._parse_args(["--self-check"])
    assert args.self_check
    assert args.config is None


def test_generate_icons_writes_valid_ico_and_icns(tmp_path: Path) -> None:
    script = REPO_ROOT / "packaging" / "generate_icons.py"
    result = subprocess.run(
        [sys.executable, str(script), "--out-dir", str(tmp_path)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert result.returncode == 0, result.stderr

    ico_path = tmp_path / "harf_drawing.ico"
    icns_path = tmp_path / "harf_drawing.icns"
    assert ico_path.is_file() and ico_path.stat().st_size > 0
    assert icns_path.is_file() and icns_path.stat().st_size > 0

    from PIL import Image

    with Image.open(ico_path) as ico:
        assert ico.format == "ICO"
        # Pillow's IcoImageFile opens the largest embedded frame by default.
        assert ico.size == (256, 256)
        embedded_widths = {w for w, _ in ico.ico.sizes()}
        assert {16, 24, 32, 48, 64, 128, 256} <= embedded_widths

    # Every frame must be a BMP (BITMAPINFOHEADER), not PNG: verify the
    # ICONDIR (6 bytes) + ICONDIRENTRY table (16 bytes each) and each
    # embedded frame's header (``bitmap_format="bmp"`` in generate_icons).
    ico_bytes = ico_path.read_bytes()
    reserved, icon_type, frame_count = struct.unpack("<HHH", ico_bytes[:6])
    assert (reserved, icon_type) == (0, 1)
    for i in range(frame_count):
        entry = ico_bytes[6 + 16 * i : 6 + 16 * (i + 1)]
        (
            _width,
            _height,
            _colors,
            _reserved_b,
            _planes,
            _bpp,
            frame_size,
            frame_offset,
        ) = struct.unpack("<BBBBHHII", entry)
        frame = ico_bytes[frame_offset : frame_offset + frame_size]
        assert len(frame) == frame_size
        # BITMAPINFOHEADER (biSize == 40); PNG frames would start with
        # the 8-byte PNG signature instead.
        assert struct.unpack("<I", frame[:4])[0] == 40
        assert not frame.startswith(b"\x89PNG")
    with Image.open(icns_path) as icns:
        assert icns.format == "ICNS"
