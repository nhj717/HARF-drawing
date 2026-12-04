"""Cyberpunk update dialog: release check, download & relaunch.

``UpdateDialog`` is the Qt face of the pure-stdlib release engine in
:mod:`app.updater`.  It opens with an automatic GitHub check (only
when the *dialog* is opened -- never at ``MainWindow`` startup), shows
the release notes, and offers environment-appropriate update actions:

* Windows installer: download + SHA-256 verify, then launch the Inno
  installer and quit for the in-place upgrade.
* Windows portable / macOS app: download + verify, reveal the file and
  show the manual install instructions.
* Source checkouts: ``git pull --ff-only`` + ``uv sync``, then restart.

All network / git work runs on :class:`app.workers.UpdateCheckWorker`
and :class:`app.workers.UpdateInstallWorker`; the dialog itself never
blocks the event loop.
"""

from __future__ import annotations

import sys
from pathlib import Path

import shiboken6
from PySide6.QtCore import QTimer, QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from app.theme import (
    AMBER,
    BG_DARK,
    BORDER_SUBTLE,
    CYAN,
    GREEN,
    RED,
    SURFACE_LOWEST,
    TEXT_MUTED,
    TEXT_PRIMARY,
    mono_font_family,
)
from app.updater import (
    ReleaseAsset,
    ReleaseInfo,
    RuntimeEnv,
    UpdateCheckResult,
    UpdateStatus,
    detect_runtime_env,
    find_checksums_asset,
    get_app_version,
    launch_installer_or_reveal,
    select_release_asset,
    spawn_source_restart,
)
from app.workers import UpdateCheckWorker, UpdateInstallWorker

__all__ = ["UpdateDialog"]

_ENV_LABELS = {
    RuntimeEnv.WINDOWS_INNO: "Windows Installer",
    RuntimeEnv.WINDOWS_PORTABLE: "Windows Portable",
    RuntimeEnv.MACOS_APP: "macOS App",
    RuntimeEnv.SOURCE_GIT: "Source (Git + uv)",
    RuntimeEnv.UNKNOWN: "Unknown",
}

_ACTION_LABELS = {
    RuntimeEnv.WINDOWS_INNO: "Install Update && Relaunch",
    RuntimeEnv.WINDOWS_PORTABLE: "Download && Open",
    RuntimeEnv.MACOS_APP: "Download && Open",
    RuntimeEnv.SOURCE_GIT: "Pull && Sync (uv)",
}

_POST_DOWNLOAD_HINTS = {
    RuntimeEnv.WINDOWS_PORTABLE: (
        "Extract the .zip over your current folder (replace the old "
        "files), then relaunch the app."
    ),
    RuntimeEnv.MACOS_APP: (
        "Drag HARF-Drawing.app to /Applications (replace the old "
        "copy), then relaunch the app."
    ),
}

_FALLBACK_RELEASE_URL = (
    "https://github.com/nhj717/HARF-drawing/releases/latest"
)

# Workers that outlived closeEvent's wait window: destroying a
# running QThread aborts the process, so park them (unparented, still
# referenced) until their run() returns, then drop the reference.
_LINGERING_WORKERS: set = set()


def _park_worker(worker) -> None:
    """Keep an unfinished worker alive past its dialog's destruction."""
    worker.setParent(None)
    _LINGERING_WORKERS.add(worker)
    worker.finished.connect(lambda w=worker: _LINGERING_WORKERS.discard(w))


def _worker_running(worker) -> bool:
    """``isRunning()`` that survives a deleted C++ worker wrapper.

    Once the dialog (and its child worker) is destroyed by Qt, calling
    ``isRunning()`` on the dangling Python wrapper raises
    ``RuntimeError``; treat that as "not running".
    """
    if worker is None or not shiboken6.isValid(worker):
        return False
    return worker.isRunning()


class UpdateDialog(QDialog):
    """Cyberpunk-themed "Check for Updates" dialog."""

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setWindowTitle("Check for Updates")
        self.setMinimumSize(520, 420)
        self._env = detect_runtime_env()
        self._result: UpdateCheckResult | None = None
        self._release: ReleaseInfo | None = None
        self._asset: ReleaseAsset | None = None
        self._checksum_asset: ReleaseAsset | None = None
        self._check_worker: UpdateCheckWorker | None = None
        self._install_worker: UpdateInstallWorker | None = None
        self._check_started = False
        self._closed = False
        self._build_ui()

    def showEvent(self, event) -> None:  # (Qt override)
        """The first show kicks off the automatic release check.

        The check starts only when the *dialog* is opened (never at
        ``MainWindow`` startup, and never for a dialog that is merely
        constructed).
        """
        super().showEvent(event)
        if not self._check_started:
            self._check_started = True
            QTimer.singleShot(0, self.start_check)

    # -- UI scaffolding ------------------------------------------------------
    def _build_ui(self) -> None:
        self.setStyleSheet(self._dialog_qss())
        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(10)

        title = QLabel("SOFTWARE UPDATE")
        title.setObjectName("update_title")
        root.addWidget(title)

        info = QGridLayout()
        info.setHorizontalSpacing(12)
        info.setVerticalSpacing(4)
        for row, (field, value) in enumerate((
            ("Current version", f"v{get_app_version()}"),
            ("Runtime mode", _ENV_LABELS.get(self._env, "Unknown")),
        )):
            field_label = QLabel(field)
            field_label.setObjectName("update_field")
            value_label = QLabel(value)
            value_label.setObjectName("update_value")
            info.addWidget(field_label, row, 0)
            info.addWidget(value_label, row, 1)
        info.setColumnStretch(1, 1)
        root.addLayout(info)

        self.status_label = QLabel("Ready.")
        self.status_label.setWordWrap(True)
        root.addWidget(self.status_label)

        self.notes_edit = QPlainTextEdit()
        self.notes_edit.setReadOnly(True)
        self.notes_edit.setPlaceholderText("Release notes")
        self.notes_edit.setVisible(False)
        root.addWidget(self.notes_edit, 1)

        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 1000)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(False)
        root.addWidget(self.progress_bar)

        buttons = QHBoxLayout()
        buttons.setSpacing(8)
        self.action_button = QPushButton()
        self.action_button.setObjectName("btn_primary")
        self.action_button.setVisible(False)
        self.action_button.clicked.connect(self._on_action_clicked)
        self.restart_button = QPushButton("Restart App")
        self.restart_button.setObjectName("btn_primary")
        self.restart_button.setVisible(False)
        self.restart_button.clicked.connect(self._restart_app)
        self.quit_button = QPushButton("Quit App")
        self.quit_button.setObjectName("btn_danger")
        self.quit_button.setVisible(False)
        self.quit_button.clicked.connect(self._quit_app)
        self.check_button = QPushButton("Check Now")
        self.check_button.clicked.connect(self.start_check)
        self.release_page_button = QPushButton("Open Release Page")
        self.release_page_button.clicked.connect(self._open_release_page)
        close_button = QPushButton("Close")
        close_button.clicked.connect(self.reject)
        for button in (
            self.action_button,
            self.restart_button,
            self.quit_button,
            self.check_button,
            self.release_page_button,
        ):
            buttons.addWidget(button)
        buttons.addStretch()
        buttons.addWidget(close_button)
        root.addLayout(buttons)

    @staticmethod
    def _dialog_qss() -> str:
        mono = mono_font_family()
        return f"""
        QDialog {{ background-color: {BG_DARK}; }}
        QLabel#update_title {{
            color: {CYAN};
            font-size: 15px;
            font-weight: 800;
            letter-spacing: 1px;
            font-family: '{mono}';
        }}
        QLabel#update_field {{ color: {TEXT_MUTED}; }}
        QLabel#update_value {{
            color: {TEXT_PRIMARY};
            font-weight: 700;
            font-family: '{mono}';
        }}
        QPlainTextEdit {{
            background-color: {SURFACE_LOWEST};
            color: {TEXT_PRIMARY};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 4px;
            font-family: '{mono}';
        }}
        """

    # -- helpers -------------------------------------------------------------
    def _set_status(self, text: str, color: str) -> None:
        self.status_label.setText(text)
        self.status_label.setStyleSheet(
            f"color: {color}; font-weight: 600;"
        )

    def _hide_install_controls(self) -> None:
        self.action_button.setVisible(False)
        self.restart_button.setVisible(False)
        self.quit_button.setVisible(False)
        self.progress_bar.setVisible(False)

    # -- release check --------------------------------------------------------
    def start_check(self) -> None:
        """Run (or re-run) the GitHub latest-release check."""
        if self._closed:
            return
        if _worker_running(self._check_worker):
            return
        self.check_button.setEnabled(False)
        self.check_button.setText("Checking...")
        self._set_status("Checking GitHub for the latest release...", CYAN)
        self._hide_install_controls()
        self._check_worker = UpdateCheckWorker(parent=self)
        self._check_worker.result_ready.connect(self._on_check_result)
        self._check_worker.error_occurred.connect(self._on_check_error)
        self._check_worker.start()

    def _on_check_result(self, result: UpdateCheckResult) -> None:
        self._result = result
        self.check_button.setEnabled(True)
        self.check_button.setText("Check Again")
        if result.status is UpdateStatus.UP_TO_DATE:
            self._set_status(
                f"You are running the latest version "
                f"(v{result.current_version}).",
                GREEN,
            )
            return
        if result.status is UpdateStatus.UPDATE_AVAILABLE and (
            result.release is not None
        ):
            self._on_update_available(result)
            return
        if result.status is UpdateStatus.NO_RELEASES:
            self._set_status(
                "No releases have been published on GitHub yet.", AMBER
            )
            return
        if result.status is UpdateStatus.RATE_LIMITED:
            self._set_status(
                result.error_message
                or "GitHub API rate limit exceeded; retry later.",
                AMBER,
            )
            return
        self._set_status(result.error_message or "Update check failed.", RED)

    def _on_check_error(self, message: str) -> None:
        self.check_button.setEnabled(True)
        self.check_button.setText("Check Again")
        self._set_status(message, RED)

    def _on_update_available(self, result: UpdateCheckResult) -> None:
        release = result.release
        assert release is not None  # guarded by the caller
        self._release = release
        if release.body:
            self.notes_edit.setPlainText(release.body)
            self.notes_edit.setVisible(True)
        latest = result.latest_version or release.tag
        assets = list(release.assets)
        self._checksum_asset = find_checksums_asset(assets)
        asset, reason = select_release_asset(assets, self._env)
        self._asset = asset
        if asset is None:
            self._set_status(
                f"Update available: v{latest} "
                f"(current v{result.current_version}). "
                f"However, {reason}",
                RED,
            )
            return
        self._set_status(
            f"Update available: v{latest} "
            f"(current v{result.current_version}).",
            AMBER,
        )
        self.action_button.setText(
            _ACTION_LABELS.get(self._env, "Download && Open")
        )
        self.action_button.setVisible(True)
        self.action_button.setEnabled(True)

    # -- install / download ----------------------------------------------------
    def _on_action_clicked(self) -> None:
        if _worker_running(self._install_worker):
            return
        self.action_button.setEnabled(False)
        self.restart_button.setVisible(False)
        self.progress_bar.setValue(0)
        self.progress_bar.setVisible(True)
        self._install_worker = UpdateInstallWorker(
            self._env,
            self._release,
            self._asset,
            self._checksum_asset,
            parent=self,
        )
        self._install_worker.status_message.connect(
            lambda message: self._set_status(message, CYAN)
        )
        self._install_worker.download_progress.connect(
            self._on_download_progress
        )
        self._install_worker.download_finished.connect(
            self._on_download_finished
        )
        self._install_worker.source_finished.connect(self._on_source_finished)
        self._install_worker.cancelled.connect(self._on_install_cancelled)
        self._install_worker.error_occurred.connect(self._on_install_error)
        self._install_worker.start()

    def _on_download_progress(
        self, fraction: float, done: int, total
    ) -> None:
        clipped = max(0.0, min(float(fraction), 1.0))
        self.progress_bar.setValue(int(round(clipped * 1000.0)))

    def _on_download_finished(self, dest: str, verified: bool) -> None:
        path = Path(dest)
        self.progress_bar.setValue(1000)
        if verified:
            self._set_status(
                f"Downloaded and SHA-256 verified: {path.name}", GREEN
            )
        else:
            self._set_status(
                f"Downloaded {path.name} "
                "(no SHA256SUMS.txt published for this release).",
                AMBER,
            )
        should_quit = launch_installer_or_reveal(self._env, path)
        if should_quit:
            self._set_status(
                f"Installer launched ({path.name}); quitting so it can "
                "upgrade the app in place...",
                CYAN,
            )
            self._quit_app()
            return
        hint = _POST_DOWNLOAD_HINTS.get(self._env)
        if hint:
            self.status_label.setText(f"{self.status_label.text()} {hint}")
        self.quit_button.setVisible(True)
        self.quit_button.setEnabled(True)

    def _on_source_finished(self, result) -> None:
        self.progress_bar.setVisible(False)
        if result.ok:
            self._set_status(
                f"{result.message} Restart the app to run the new version.",
                GREEN,
            )
            self.restart_button.setVisible(True)
            self.restart_button.setEnabled(True)
        else:
            self._set_status(result.message, RED)
            self.action_button.setEnabled(True)

    def _on_install_cancelled(self) -> None:
        self._set_status("Update cancelled.", AMBER)
        self.progress_bar.setVisible(False)
        self.action_button.setEnabled(True)

    def _on_install_error(self, message: str) -> None:
        self._set_status(message, RED)
        self.progress_bar.setVisible(False)
        self.action_button.setEnabled(True)

    # -- fallbacks / restart / quit ---------------------------------------------
    def _open_release_page(self) -> None:
        url = (
            self._release.html_url
            if self._release is not None and self._release.html_url
            else _FALLBACK_RELEASE_URL
        )
        QDesktopServices.openUrl(QUrl(url))

    def _restart_app(self) -> None:
        spawn_source_restart(sys.argv[1:])
        self.accept()

    def _quit_app(self) -> None:
        parent = self.parent()
        host = parent.window() if isinstance(parent, QWidget) else None
        if isinstance(host, QMainWindow):
            # Closing the main window also closes (and joins) this
            # dialog through MainWindow.closeEvent.
            host.close()
            return
        QApplication.quit()

    # -- shutdown -------------------------------------------------------------------
    def _stop_workers(self) -> None:
        """Cooperatively cancel + wait on any active update worker."""
        for worker in (self._check_worker, self._install_worker):
            if not _worker_running(worker):
                continue
            worker.cancel()
            worker.wait(5000)
            if _worker_running(worker):
                # Still running after the grace window: destroying a
                # running QThread aborts the process, so park it
                # (unparented, still referenced) until run() returns.
                _park_worker(worker)
        # Detach the (now finished) workers from this dialog *before*
        # the main window deleteLater()s the dialog: a still-parented
        # worker would be destroyed together with it, and any later
        # ``worker.isRunning()`` on a live Python reference would raise
        # RuntimeError. The dialog keeps its Python references, so the
        # worker's C++ object lives until the wrapper is
        # garbage-collected -- which can only happen after the worker
        # has finished.
        for worker in (self._check_worker, self._install_worker):
            if worker is not None and shiboken6.isValid(worker):
                worker.setParent(None)

    def done(self, result) -> None:  # (Qt override)
        # QDialog::reject() / Esc / the Close button all funnel through
        # done() *without* a closeEvent, so workers are joined here.
        self._closed = True
        self._stop_workers()
        super().done(result)

    def closeEvent(self, event) -> None:  # (Qt override)
        self._closed = True
        self._stop_workers()
        super().closeEvent(event)
