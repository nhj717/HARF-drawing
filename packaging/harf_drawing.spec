# -*- mode: python ; coding: utf-8 -*-
# PyInstaller spec for the HARF-Drawing desktop workstation.
#
# Build a self-contained ``--onedir`` bundle (HARF-Drawing executable plus
# its ``_internal`` support directory) from the repository root:
#
#     uv run --no-sync pyinstaller packaging/harf_drawing.spec \
#         --noconfirm --clean
#
# Prerequisites: ``packaging/generate_icons.py`` has produced
# ``packaging/build/harf_drawing.ico`` / ``.icns``.
#
# The bundle version comes from the ``HARF_VERSION`` environment variable
# if set, otherwise from ``pyproject.toml``.

import os
import re
import sys
from pathlib import Path

ROOT = Path(SPECPATH).resolve().parent
APP_NAME = "HARF-Drawing"
BUNDLE_ID = "com.nhj717.harf-drawing"


def _app_version() -> str:
    env_version = os.environ.get("HARF_VERSION", "").strip()
    if env_version:
        return env_version
    pyproject = ROOT / "pyproject.toml"
    if pyproject.is_file():
        match = re.search(
            r'^version\s*=\s*"([^"]+)"',
            pyproject.read_text(encoding="utf-8"),
            re.MULTILINE,
        )
        if match:
            return match.group(1)
    return "1.0.0"


VERSION = _app_version()
ICON_DIR = ROOT / "packaging" / "build"
ICON_WIN = ICON_DIR / "harf_drawing.ico"
ICON_MAC = ICON_DIR / "harf_drawing.icns"

# Persist the exact build version next to the generated icons so that
# frozen builds (and CI) can read it back without importlib.metadata.
# The file is also bundled into the app via ``datas`` below.
ICON_DIR.mkdir(parents=True, exist_ok=True)
VERSION_FILE = ICON_DIR / "VERSION"
VERSION_FILE.write_text(VERSION + "\n", encoding="utf-8")

a = Analysis(
    [str(ROOT / "app" / "main.py")],
    pathex=[str(ROOT)],
    binaries=[],
    datas=[
        (str(ROOT / "reference" / "logo.png"), "reference"),
        (str(ROOT / "reference" / "github-mark.png"), "reference"),
        (str(ROOT / "pyproject.toml"), "."),
        (str(VERSION_FILE), "."),
    ],
    hiddenimports=[
        "PIL",
        "PIL.Image",
        "PIL.TiffImagePlugin",
        "matplotlib.backends.backend_qtagg",
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        "tkinter",
        "_tkinter",
        "PyQt5",
        "PyQt6",
        "IPython",
        "jupyter",
        "pytest",
        "ruff",
    ],
    noarchive=False,
    optimize=0,
)
pyz = PYZ(a.pure)

exe_icon = None
if sys.platform == "win32":
    # Fail fast: never silently build a Windows executable with the
    # default PyInstaller icon because the generated .ico is missing.
    if not ICON_WIN.is_file():
        raise FileNotFoundError(
            f"missing {ICON_WIN}; run "
            "'uv run python packaging/generate_icons.py' before building"
        )
    exe_icon = str(ICON_WIN)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    icon=exe_icon,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name=APP_NAME,
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name=f"{APP_NAME}.app",
        icon=str(ICON_MAC) if ICON_MAC.is_file() else None,
        bundle_identifier=BUNDLE_ID,
        version=VERSION,
        info_plist={
            "CFBundleName": APP_NAME,
            "CFBundleDisplayName": APP_NAME,
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "NSHighResolutionCapable": True,
            "LSMinimumSystemVersion": "11.0",
        },
    )
