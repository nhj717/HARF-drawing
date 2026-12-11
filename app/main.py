"""Application entry point for the HARF drawing workstation.

Run either as ``uv run harf-drawing`` (console script) or via
``python -m app.main``.  ``--help`` prints the usage and exits before
any Qt event loop starts; ``--self-check`` verifies imports and bundled
assets (used to smoke-test PyInstaller-frozen builds) without launching
the GUI.
"""

from __future__ import annotations

import argparse
import importlib
import multiprocessing
import sys
from pathlib import Path

from PySide6.QtCore import QLocale
from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication

from app.main_window import _LOGO_PATH, MainWindow
from app.widgets.no_wheel import install_no_wheel_filter
from src.io_utils import default_user_config_path

__all__ = ["main"]

_APP_NAME = "HARF-Drawing"
_APP_DISPLAY_NAME = "HARF Drawing Simulation Workstation"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="harf-drawing",
        description=(
            "HARF (Heat-Assisted Robust Fiber) drawing simulation "
            "workstation: MATLAB v1.5 port with a PySide6 GUI."
        ),
    )
    parser.add_argument(
        "--config",
        default=None,
        help="path to a .json configuration file to load at startup "
        "(also used for auto-save on exit)",
    )
    parser.add_argument(
        "--self-check",
        action="store_true",
        help="verify imports and bundled assets (src, app, icons), then "
        "exit with status 0 without launching the GUI",
    )
    return parser.parse_args(argv)


def _resolve_config_path(args: argparse.Namespace) -> Path:
    """Config used at startup: ``--config`` or the last-session default."""
    return Path(args.config) if args.config else default_user_config_path()


def _set_windows_app_user_model_id() -> None:
    """Give Windows taskbar entries a stable explicit AppUserModelID.

    Without this, a PyInstaller-frozen window can group under the generic
    ``python.exe`` identity instead of the app icon/name.  Failures are
    silently ignored (older Windows or restricted environments).
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(
            "nhj717.HARF-Drawing"
        )
    except (OSError, AttributeError):  # pragma: no cover - Windows only
        pass


def _self_check() -> int:
    """Smoke-check a (possibly frozen) build without the Qt event loop.

    Verifies that the ``src`` and ``app`` packages import cleanly and that
    the bundled icon assets (``reference/logo.png``,
    ``reference/github-mark.png``) resolve to existing files.  Returns 0 on
    success, 1 on any failure; never instantiates ``QApplication``.
    """
    failures: list[str] = []
    for module_name in ("src", "app", "app.main_window"):
        try:
            importlib.import_module(module_name)
        except Exception as exc:  # noqa: BLE001 - report and keep checking
            failures.append(f"cannot import {module_name}: {exc}")
    try:
        from app.updater import get_app_version

        app_version = get_app_version()
    except Exception as exc:  # noqa: BLE001 - report and keep checking
        failures.append(f"cannot determine app version: {exc}")
    else:
        if not app_version:
            failures.append("app version resolved to an empty string")
    from app.main_window import _GITHUB_ICON_PATH, _LOGO_PATH

    for label, path in (
        ("reference/logo.png", _LOGO_PATH),
        ("reference/github-mark.png", _GITHUB_ICON_PATH),
    ):
        if not path.is_file():
            failures.append(f"missing bundled asset {label} at {path}")
    if failures:
        for failure in failures:
            print(f"self-check FAILED: {failure}", file=sys.stderr)
        return 1
    print("self-check OK: src, app, and bundled assets resolved")
    return 0


def main(argv: list[str] | None = None) -> int:
    # PyInstaller-frozen builds on Windows need this before any worker
    # process might be spawned.
    multiprocessing.freeze_support()
    args = _parse_args(argv)
    if args.self_check:
        return _self_check()
    # Force the C locale ('.' decimal separator) regardless of the OS
    # locale, so every numeric field formats/accepts '.' decimals.
    QLocale.setDefault(QLocale.c())
    _set_windows_app_user_model_id()
    app = QApplication.instance() or QApplication(
        ["harf-drawing"] if argv is not None else sys.argv
    )
    # Give every top-level window (and the Windows taskbar) the bundled
    # logo before the first window is created.
    if _LOGO_PATH.exists():
        app.setWindowIcon(QIcon(str(_LOGO_PATH)))
    app.setApplicationName(_APP_NAME)
    app.setApplicationDisplayName(_APP_DISPLAY_NAME)
    # Accidental wheel scrolling must never change an input value.
    install_no_wheel_filter(app)
    window = MainWindow(config_path=_resolve_config_path(args))
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
