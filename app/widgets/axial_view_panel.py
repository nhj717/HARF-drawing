"""Shared 12-view plot/schematic panel and solver tab UI helpers."""

from __future__ import annotations

from PySide6.QtWidgets import (
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from app.theme import RED, SURFACE_LOWEST
from app.widgets.cross_section_canvas import CrossSectionCanvas
from app.widgets.plot_canvas import (
    AXIAL_VIEWS,
    SCHEMATIC_VIEW,
    TEMPERATURE_VIEW,
    PlotCanvas,
)
from src.io_utils import export_results_table
from src.models import SimulationInputs, SimulationResult

__all__ = [
    "AxialViewPanel",
    "WorkerUiMixin",
    "export_results_dialog",
    "make_error_banner",
]


def make_error_banner() -> QLabel:
    """Hidden word-wrapped red diagnostic banner."""
    banner = QLabel("")
    banner.setWordWrap(True)
    banner.setStyleSheet(
        f"background: {SURFACE_LOWEST}; border: 1px solid {RED}; "
        f"padding: 6px; color: {RED};"
    )
    banner.hide()
    return banner


def export_results_dialog(
    parent: QWidget,
    result: SimulationResult | None,
    default_name: str,
    dialog_title: str,
    status_label: QLabel,
    fmt: str,
    get_save_file_name=QFileDialog.getSaveFileName,
) -> None:
    """Export a ``SimulationResult`` to ``.csv`` or ``.txt`` via dialog."""
    if result is None:
        status_label.setText("Nothing to export yet.")
        return
    path, _ = get_save_file_name(
        parent, dialog_title, default_name, f"Results (*.{fmt})"
    )
    if not path:
        return
    try:
        export_results_table(result, path, fmt=fmt)
    except (OSError, ValueError) as exc:
        status_label.setText(f"Export failed: {exc}")
        return
    status_label.setText(f"Results saved to {path}")


class AxialViewPanel(QWidget):
    """Right-hand 12-view plot + scrubbed cross-section stack."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.viewCombo = QComboBox()
        self.viewCombo.addItems(AXIAL_VIEWS)
        self.viewCombo.setCurrentText(TEMPERATURE_VIEW)
        self.plotCanvas = PlotCanvas()
        self.crossSection = CrossSectionCanvas()
        self.view_stack = QStackedWidget()
        self.view_stack.addWidget(self.plotCanvas)  # index 0
        self.view_stack.addWidget(self.crossSection)  # index 1

        self.header_layout = QHBoxLayout()
        self.header_layout.addWidget(QLabel("View:"))
        self.header_layout.addWidget(self.viewCombo)
        self.header_layout.addStretch(1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addLayout(self.header_layout)
        layout.addWidget(self.view_stack, stretch=1)

    def show_view(
        self,
        view: str,
        result: SimulationResult | None,
        last_inputs: SimulationInputs | None,
        empty_message: str,
    ) -> None:
        """Render the selected axial view, schematic, or empty prompt."""
        if view == SCHEMATIC_VIEW:
            self.view_stack.setCurrentIndex(1)
            self.crossSection.set_result(result)
            return
        self.view_stack.setCurrentIndex(0)
        if result is not None:
            self.plotCanvas.draw_axial_view(result, view)
        elif last_inputs is not None and view.startswith("Temperature"):
            self.plotCanvas.plot_initial_furnace_temperature(
                last_inputs.L,
                last_inputs.Lfour,
                last_inputs.Tmax_C,
                last_inputs.Text_C,
                last_inputs.furnace_profile_expr,
            )
        else:
            self.plotCanvas.clear(empty_message)

    def refresh_pre_run_profile(
        self, inputs: SimulationInputs, *, has_result: bool
    ) -> bool:
        """Update pre-run furnace temperature profile if visible.

        Returns ``True`` when pre-run inputs should be cached by caller.
        """
        if has_result or self.view_stack.currentIndex() == 1:
            return False
        if self.viewCombo.currentText() != TEMPERATURE_VIEW:
            return True
        self.plotCanvas.plot_initial_furnace_temperature(
            inputs.L,
            inputs.Lfour,
            inputs.Tmax_C,
            inputs.Text_C,
            inputs.furnace_profile_expr,
        )
        return True


class WorkerUiMixin:
    """Shared worker progress, cancellation, and finish wiring for tabs."""

    def _attach_worker_common(
        self, worker, on_result, on_error
    ) -> None:
        self._worker = worker
        worker.progress.connect(self._on_progress)
        worker.status_changed.connect(self.status_label.setText)
        worker.result_ready.connect(on_result)
        worker.error_occurred.connect(on_error)
        worker.finished.connect(self._on_worker_finished)
        self.runButton.setEnabled(False)
        self.cancelButton.setEnabled(True)
        self.progress_bar.setValue(0)
        worker.start()

    def _on_cancel(self) -> None:
        if self._worker is not None:
            self.status_label.setText("Cancelling...")
            self._worker.cancel()

    def _on_progress(self, message: str, frac: float) -> None:
        self.status_label.setText(message)
        self.progress_bar.setValue(int(max(0.0, min(1.0, frac)) * 100))

    def _on_worker_finished(self) -> None:
        self.runButton.setEnabled(True)
        self.cancelButton.setEnabled(False)
        self.progress_bar.setValue(100)
        self._worker = None
