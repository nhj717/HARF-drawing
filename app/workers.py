"""Background workers (``QThread`` + cooperative cancel).

The simulation / optimization workers wrap the *never-raising* core
solvers (:func:`src.solvers.run_direct_simulation` and
:func:`src.solvers.run_optimization`) so the Qt event loop can never
be crashed by a computation.  Cancellation is cooperative through a
``threading.Event`` checked by the solvers between ODE evaluations.

The update workers wrap the pure-stdlib release engine in
:mod:`app.updater` (GitHub release checks, SHA-256-verified downloads,
``git``-based source updates) with the same cooperative-cancel
pattern.
"""

from __future__ import annotations

import threading
import urllib.request

from PySide6.QtCore import QThread, Signal

from app.updater import (
    ChecksumMismatchError,
    DownloadCancelled,
    ReleaseAsset,
    ReleaseInfo,
    RuntimeEnv,
    download_and_verify_asset,
    download_staging_dir,
    fetch_latest_release,
    get_app_version,
    parse_sha256sums,
    run_source_git_update,
)
from src.models import (
    OptimizationInputs,
    SimulationInputs,
)
from src.solvers import DEFAULT_DZ, run_direct_simulation, run_optimization

__all__ = [
    "OptimizationWorker",
    "SimulationWorker",
    "UpdateCheckWorker",
    "UpdateInstallWorker",
]


class SimulationWorker(QThread):
    """Runs one direct simulation off the GUI thread."""

    progress = Signal(str, float)
    status_changed = Signal(str)
    result_ready = Signal(object)  # SimulationResult
    error_occurred = Signal(str)

    def __init__(
        self,
        inputs: SimulationInputs,
        dz: float = DEFAULT_DZ,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._inputs = inputs
        self._dz = dz
        self._cancel_event = threading.Event()

    # -- control -----------------------------------------------------------
    def cancel(self) -> None:
        """Request cooperative cancellation (honored within one ODE eval)."""
        self._cancel_event.set()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event

    # -- thread body ---------------------------------------------------------
    def run(self) -> None:  # noqa: N802 (Qt override)
        self.status_changed.emit("Running direct computation...")
        try:
            result = run_direct_simulation(
                self._inputs,
                dz=self._dz,
                cancel_event=self._cancel_event,
                progress=lambda msg, frac: self.progress.emit(msg, frac),
            )
        except Exception as exc:  # noqa: BLE001 - GUI must never crash
            self.error_occurred.emit(
                f"Unexpected simulation error: {type(exc).__name__}: {exc}"
            )
            return
        self.status_changed.emit(_status_text(result.status.value))
        self.result_ready.emit(result)


class OptimizationWorker(QThread):
    """Runs the (Tmax, Pcore, DeltaP_i) optimization off the GUI thread."""

    progress = Signal(str, float)
    status_changed = Signal(str)
    result_ready = Signal(object)  # OptimizationResult
    error_occurred = Signal(str)

    def __init__(
        self,
        inputs: SimulationInputs,
        opt: OptimizationInputs,
        dz: float = DEFAULT_DZ,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._inputs = inputs
        self._opt = opt
        self._dz = dz
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event

    def run(self) -> None:  # noqa: N802 (Qt override)
        self.status_changed.emit("Running optimization...")
        try:
            result = run_optimization(
                self._inputs,
                self._opt,
                dz=self._dz,
                cancel_event=self._cancel_event,
                progress=lambda msg, frac: self.progress.emit(msg, frac),
            )
        except Exception as exc:  # noqa: BLE001 - GUI must never crash
            self.error_occurred.emit(
                f"Unexpected optimization error: {type(exc).__name__}: {exc}"
            )
            return
        self.status_changed.emit(_status_text(result.status.value))
        self.result_ready.emit(result)


def _status_text(value: str) -> str:
    return f"Finished ({value})." if value != "cancelled" else "Cancelled."


class UpdateCheckWorker(QThread):
    """Runs one GitHub latest-release query off the GUI thread."""

    result_ready = Signal(object)  # UpdateCheckResult
    error_occurred = Signal(str)

    def __init__(
        self,
        repo: str = "nhj717/HARF-drawing",
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._repo = repo

    # -- control -----------------------------------------------------------
    def cancel(self) -> None:
        """No cooperative cancel point (one ``urlopen``); parity API."""

    # -- thread body ---------------------------------------------------------
    def run(self) -> None:  # noqa: N802 (Qt override)
        try:
            result = fetch_latest_release(repo=self._repo)
        except Exception as exc:  # noqa: BLE001 - GUI must never crash
            self.error_occurred.emit(
                f"Unexpected update-check error: "
                f"{type(exc).__name__}: {exc}"
            )
            return
        self.result_ready.emit(result)


class UpdateInstallWorker(QThread):
    """Downloads / installs one release update off the GUI thread.

    ``SOURCE_GIT`` runs the ``git pull --ff-only`` + ``uv sync``
    pipeline.  Packaged environments fetch ``SHA256SUMS.txt`` (when
    published), stream-download the selected asset, verify its SHA-256
    and stage it for :func:`app.updater.launch_installer_or_reveal`.
    """

    status_message = Signal(str)
    source_finished = Signal(object)  # SourceUpdateResult
    download_progress = Signal(float, int, object)  # frac, bytes, total
    download_finished = Signal(str, bool)  # dest_path, verified
    cancelled = Signal()
    error_occurred = Signal(str)

    def __init__(
        self,
        mode: RuntimeEnv,
        release: ReleaseInfo | None,
        asset: ReleaseAsset | None,
        checksum_asset: ReleaseAsset | None,
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._mode = mode
        self._release = release
        self._asset = asset
        self._checksum_asset = checksum_asset
        self._cancel_event = threading.Event()

    def cancel(self) -> None:
        self._cancel_event.set()

    @property
    def cancel_event(self) -> threading.Event:
        return self._cancel_event

    # -- thread body ---------------------------------------------------------
    def run(self) -> None:  # noqa: N802 (Qt override)
        if self._mode is RuntimeEnv.SOURCE_GIT:
            self.status_message.emit(
                "Updating the source checkout (git pull --ff-only)..."
            )
            try:
                result = run_source_git_update(
                    progress_cb=self.status_message.emit
                )
            except Exception as exc:  # noqa: BLE001 - GUI must never crash
                self.error_occurred.emit(
                    f"Unexpected source-update error: "
                    f"{type(exc).__name__}: {exc}"
                )
                return
            self.source_finished.emit(result)
            return
        try:
            dest_path, verified = self._run_packaged_update()
        except DownloadCancelled:
            self.cancelled.emit()
            return
        except Exception as exc:  # noqa: BLE001 - GUI must never crash
            self.error_occurred.emit(
                f"Unexpected update error: {type(exc).__name__}: {exc}"
            )
            return
        self.download_finished.emit(dest_path, verified)

    # -- packaged downloads ------------------------------------------------
    def _run_packaged_update(self) -> tuple[str, bool]:
        """Download + verify the selected asset; ``(dest, verified)``."""
        if self._release is None or self._asset is None:
            raise RuntimeError("no release asset selected for this update")
        expected_sha256 = self._expected_sha256()
        dest = download_staging_dir(self._release.tag) / self._asset.name
        self.status_message.emit(f"Downloading {self._asset.name}...")
        path = download_and_verify_asset(
            self._asset.url,
            dest,
            expected_sha256=expected_sha256,
            cancel_event=self._cancel_event,
            progress_cb=self._emit_download_progress,
        )
        return str(path), expected_sha256 is not None

    def _expected_sha256(self) -> str | None:
        """Expected digest from the release's ``SHA256SUMS.txt``."""
        if self._checksum_asset is None:
            return None
        self.status_message.emit("Fetching SHA256SUMS.txt...")
        request = urllib.request.Request(
            self._checksum_asset.url,
            headers={"User-Agent": f"HARF-Drawing/{get_app_version()}"},
        )
        with urllib.request.urlopen(request, timeout=30.0) as response:
            text = response.read().decode("utf-8", errors="replace")
        sums = parse_sha256sums(text)
        if self._asset is None or self._asset.name not in sums:
            name = self._asset.name if self._asset else "<none>"
            raise ChecksumMismatchError(
                f"SHA256SUMS.txt does not list an entry for '{name}'; "
                "refusing to download without a verifiable checksum"
            )
        return sums[self._asset.name]

    def _emit_download_progress(
        self, fraction: float, done: int, total: int | None
    ) -> None:
        self.download_progress.emit(fraction, done, total)
