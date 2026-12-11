"""Main workstation window: 7-tab layout, menu/toolbar, config I/O.

``MainWindow`` wires the six tabs together, owns the worker lifecycle
(asynchronous runs with cooperative cancellation and a graceful
``closeEvent`` shutdown), and provides **Load Config** / **Save Config**
(``.json``) and **Reset Defaults** actions.  When a ``config_path`` is
supplied the current configuration is auto-saved there on close, so
tests never touch the user's home directory.
"""

from __future__ import annotations

import contextlib
import json
from pathlib import Path

from PySide6.QtCore import QLocale, Qt, QTimer, QUrl
from PySide6.QtGui import QAction, QDesktopServices, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QLabel,
    QMainWindow,
    QStatusBar,
    QTabWidget,
)

from app.dialogs.update_dialog import UpdateDialog
from app.tabs.tab_cane_drawing import CaneDrawingTab
from app.tabs.tab_capillaries import CapillariesTab
from app.tabs.tab_direct import DirectTab
from app.tabs.tab_jacket import JacketTab
from app.tabs.tab_optimization import OptimizationTab
from app.tabs.tab_parameters import ParameterTab
from app.tabs.tab_scaling import ScalingTab
from app.theme import build_cyberpunk_qss, set_application_font
from app.updater import GITHUB_URL, get_app_version, resource_root
from app.widgets.cross_section_canvas import CrossSectionCanvas
from app.widgets.no_wheel import install_no_wheel_filter
from app.widgets.plot_canvas import PlotCanvas
from app.workers import (
    CaneDrawWorker,
    CaneSweepWorker,
    OptimizationWorker,
    SimulationWorker,
)
from src.io_utils import (
    load_config_json,
    read_ui_state,
    save_config_json,
)
from src.models import (
    CaneDrawInputs,
    CaneDrawResult,
    OptimizationResult,
    RingSpec,
    SimulationInputs,
    compute_derived_targets,
    default_optimization_inputs,
    default_simulation_inputs,
)
from src.scaling import solver_inputs_to_scaling

__all__ = ["MainWindow"]


# Zero-duplication asset resolution: the single canonical (frozen
# ``sys._MEIPASS``-aware) implementation lives in ``app.updater``.
# The alias preserves ``app.main_window._resource_root`` for existing
# callers and tests.
_resource_root = resource_root


def get_resource_path(rel: str | Path) -> Path:
    """Resolve a bundled asset (e.g. ``"reference/logo.png"``)."""
    return _resource_root() / rel


# Bundled assets: resolved from ``sys._MEIPASS`` in frozen builds and from
# the repo root otherwise, so the app runs from any cwd either way.
_REPO_ROOT = _resource_root()
_LOGO_PATH = get_resource_path("reference/logo.png")
_GITHUB_ICON_PATH = get_resource_path("reference/github-mark.png")


class MainWindow(QMainWindow):
    """The HARF Drawing Simulation Workstation main window."""

    def __init__(self, config_path: str | Path | None = None) -> None:
        super().__init__()
        # Idempotent app-level guard: wheel scrolling over a spinbox /
        # combo / slider is forwarded to the enclosing scroll area and
        # never changes an input value.
        install_no_wheel_filter()
        # Force the C locale ('.' decimal separator) on every widget of
        # this window, even when the OS runs e.g. German (de_DE).
        QLocale.setDefault(QLocale.c())
        # Resolve the app font to an installed family BEFORE any widget
        # (or Matplotlib canvas) is created: the Qt default resolves
        # through the missing "Sans Serif" alias and logs a
        # ``qt.qpa.fonts`` warning on first use.
        set_application_font()
        self.setWindowTitle("HARF Drawing Simulation Workstation")
        self.resize(1280, 800)
        self.setStyleSheet(build_cyberpunk_qss())
        self.config_path = Path(config_path) if config_path else None

        self.parameter_tab = ParameterTab()
        self.jacket_tab = JacketTab()
        self.capillaries_tab = CapillariesTab()
        self.direct_tab = DirectTab()
        self.optimization_tab = OptimizationTab()
        self.scaling_tab = ScalingTab()
        self.cane_drawing_tab = CaneDrawingTab()

        self.tabs = QTabWidget()
        self.tabs.addTab(self.parameter_tab, "Parameters")
        self.tabs.addTab(self.jacket_tab, "Jacket")
        self.tabs.addTab(self.capillaries_tab, "Capillaries")
        self.tabs.addTab(self.direct_tab, "Direct computation")
        self.tabs.addTab(self.optimization_tab, "Optimization")
        self.tabs.addTab(self.scaling_tab, "Cane & Stack")
        self.tabs.addTab(self.cane_drawing_tab, "Cane Drawing")
        self.setCentralWidget(self.tabs)
        # Never elide ("...") the six tab titles when the window narrows:
        # disable elision + tab expansion and allow scroll buttons instead.
        bar = self.tabs.tabBar()
        bar.setElideMode(Qt.TextElideMode.ElideNone)
        bar.setUsesScrollButtons(True)
        bar.setExpanding(False)
        self.tabs.setElideMode(Qt.TextElideMode.ElideNone)
        self.tabs.setUsesScrollButtons(True)

        self._direct_worker: SimulationWorker | None = None
        self._optimization_worker: OptimizationWorker | None = None
        self._cane_worker: CaneDrawWorker | CaneSweepWorker | None = None
        self._update_dialog: UpdateDialog | None = None
        # Last successfully built inputs (skips no-op cross-tab refreshes).
        self._last_cross_tab_inputs: SimulationInputs | None = None

        # -- live-edit autosave & exit persistence ------------------------
        self._loading_config = False
        self._suppress_refresh = False
        # Guards closeEvent- and aboutToQuit-driven saves from running
        # twice for the same window.
        self._closed = False
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setSingleShot(True)
        self._autosave_timer.setInterval(500)  # ms, debounced
        self._autosave_timer.timeout.connect(self._autosave)
        self.scaling_tab.state_changed.connect(self._schedule_autosave)
        # macOS Cmd+Q / QApplication.quit() exits never reach closeEvent:
        # persist on aboutToQuit too.  Qt severs the connection as soon
        # as this window's C++ object dies and closeEvent disconnects it
        # explicitly, so several windows can share one QApplication
        # (pytest) without stale-slot RuntimeErrors.
        self._about_to_quit_app = QApplication.instance()
        if self._about_to_quit_app is not None:
            self._about_to_quit_app.aboutToQuit.connect(
                self._on_about_to_quit
            )

        self._build_menu()
        self._build_statusbar()
        self._wire_tabs()
        self._apply_icons()

        if self.config_path is not None and self.config_path.exists():
            try:
                self.load_config(self.config_path)
            except Exception:  # noqa: BLE001 - keep the GUI alive
                self.statusBar().showMessage(
                    f"Could not load config {self.config_path}; "
                    "defaults kept."
                )

    # -- UI scaffolding ------------------------------------------------------
    def _build_menu(self) -> None:
        file_menu = self.menuBar().addMenu("&File")

        self.load_action = QAction("&Load Config...", self)
        self.load_action.setShortcut("Ctrl+O")
        self.load_action.triggered.connect(self._on_load_config)
        file_menu.addAction(self.load_action)

        self.save_action = QAction("&Save Config...", self)
        self.save_action.setShortcut("Ctrl+S")
        self.save_action.triggered.connect(self._on_save_config)
        file_menu.addAction(self.save_action)

        file_menu.addSeparator()
        self.reset_action = QAction("&Reset Defaults", self)
        self.reset_action.triggered.connect(self.reset_defaults)
        file_menu.addAction(self.reset_action)

        file_menu.addSeparator()
        exit_action = QAction("E&xit", self)
        exit_action.triggered.connect(self.close)
        file_menu.addAction(exit_action)

        toolbar = self.addToolBar("Main")
        toolbar.setMovable(False)
        toolbar.addAction(self.load_action)
        toolbar.addAction(self.save_action)
        toolbar.addAction(self.reset_action)
        # Update checks are strictly user-initiated: the action only
        # opens the dialog (no network call happens here, and none at
        # startup).
        self.update_action = QAction("Check for Updates...", self)
        self.update_action.triggered.connect(self._open_update_dialog)
        toolbar.addAction(self.update_action)

        if _GITHUB_ICON_PATH.exists():
            self.github_action = QAction(
                QIcon(str(_GITHUB_ICON_PATH)), "Open GitHub page", self
            )
            self.github_action.triggered.connect(
                lambda: QDesktopServices.openUrl(QUrl(GITHUB_URL))
            )
            toolbar.addAction(self.github_action)

        help_menu = self.menuBar().addMenu("&Help")
        help_update_action = QAction("Check for &Updates...", self)
        help_update_action.triggered.connect(self._open_update_dialog)
        help_menu.addAction(help_update_action)
        self.help_update_action = help_update_action

    def _build_statusbar(self) -> None:
        sb = QStatusBar()
        self.setStatusBar(sb)
        sb.showMessage("Ready.")
        self.version_label = QLabel(f"v{get_app_version()}")
        self.version_label.setToolTip("Application version")
        sb.addPermanentWidget(self.version_label)

    def _apply_icons(self) -> None:
        if _LOGO_PATH.exists():
            self.setWindowIcon(QIcon(QPixmap(str(_LOGO_PATH))))

    # -- update dialog ---------------------------------------------------------
    def _open_update_dialog(self) -> None:
        """Open the (non-modal) update dialog; never checks on startup."""
        if self._update_dialog is not None:
            self._update_dialog.raise_()
            self._update_dialog.activateWindow()
            return
        dialog = UpdateDialog(self)
        self._update_dialog = dialog
        dialog.finished.connect(self._on_update_dialog_finished)
        dialog.show()

    def _on_update_dialog_finished(self) -> None:
        dialog = self._update_dialog
        self._update_dialog = None
        if dialog is not None:
            dialog.deleteLater()

    def _wire_tabs(self) -> None:
        self.parameter_tab.inputs_changed.connect(
            self._refresh_cross_tab_state
        )
        self.jacket_tab.geometry_changed.connect(
            self._refresh_cross_tab_state
        )
        self.jacket_tab.expressions_changed.connect(
            self._refresh_cross_tab_state
        )
        self.capillaries_tab.inputs_changed.connect(
            self._refresh_cross_tab_state
        )
        self.direct_tab.inputs_changed.connect(self._refresh_cross_tab_state)
        self.direct_tab.run_requested.connect(self.run_direct)
        self.direct_tab.result_ready.connect(self._on_direct_result)
        self.optimization_tab.run_requested.connect(self.run_optimization)
        self.optimization_tab.apply_requested.connect(self._on_apply_solution)
        self.optimization_tab.set_inputs_provider(self.build_inputs)
        self.scaling_tab.pull_requested.connect(self._on_scaling_pull)
        self.scaling_tab.push_requested.connect(self._on_scaling_push)
        self.cane_drawing_tab.run_requested.connect(self.run_cane_draw)
        self.cane_drawing_tab.sweep_requested.connect(self.run_cane_sweep)
        self.cane_drawing_tab.pull_stack_requested.connect(
            self._on_cane_pull_stack
        )
        self.cane_drawing_tab.push_scaling_requested.connect(
            self._on_cane_push_scaling
        )
        self.cane_drawing_tab.state_changed.connect(self._schedule_autosave)
        self.cane_drawing_tab.state_changed.connect(
            self._refresh_cane_pre_run_profile
        )
        self._refresh_cross_tab_state()

    @contextlib.contextmanager
    def _batch_update(self):
        """Coalesce multi-tab programmatic edits into a single refresh."""
        prev = self._suppress_refresh
        self._suppress_refresh = True
        try:
            yield
        finally:
            self._suppress_refresh = prev
        if not self._suppress_refresh:
            self._refresh_cross_tab_state()

    # -- cross-tab state --------------------------------------------------------
    def _refresh_cross_tab_state(self) -> None:
        """Propagate every tab edit into all live plots and badges."""
        if self._suppress_refresh:
            return
        r0, _ = self.jacket_tab.geometry()
        self.capillaries_tab.update_contact_badge(
            r0, int(self.capillaries_tab.ncapSpinBox.value())
        )
        nb = self.capillaries_tab.nb_nested
        self.direct_tab.set_nb_nested(nb)
        self.optimization_tab.set_nb_nested(nb)
        try:
            inputs = self.build_inputs()
        except (TypeError, ValueError):  # invalid intermediate state
            self._last_cross_tab_inputs = None
            self.optimization_tab.update_preview()
            return
        if inputs == self._last_cross_tab_inputs:
            return  # identical state: every plot/badge is already current
        self._last_cross_tab_inputs = inputs
        self.parameter_tab.refresh_furnace_profile(
            inputs, tmax_c=inputs.Tmax_C
        )
        self.jacket_tab.refresh_material_comparison(
            self.capillaries_tab.material_exprs()
        )
        self.capillaries_tab.refresh_material_plot(
            self.jacket_tab.material_exprs()
        )
        self.direct_tab.refresh_pre_run_profile(inputs)
        self.optimization_tab.refresh_pre_run_profile(inputs)
        self.optimization_tab.update_preview(inputs)
        self._refresh_cane_pre_run_profile()

    def _refresh_cane_pre_run_profile(self) -> None:
        """Update Tab 7's inherited furnace profile before its first run."""
        if self._suppress_refresh:
            return
        try:
            cane_inputs, _cfg = self.build_cane_inputs()
        except (TypeError, ValueError):
            return
        self.cane_drawing_tab.refresh_pre_run_profile(cane_inputs)

    # -- input assembly -----------------------------------------------------------
    def build_inputs(self) -> SimulationInputs:
        """Merge every tab into one validated-later SimulationInputs."""
        fields: dict = {}
        fields.update(self.parameter_tab.to_fields())
        fields.update(self.jacket_tab.to_fields())
        fields.update(self.capillaries_tab.to_fields())
        nb_nested = self.capillaries_tab.nb_nested
        fields.update(self.direct_tab.to_fields(nb_nested))
        return SimulationInputs(**fields)

    def build_cane_inputs(self) -> tuple[SimulationInputs, CaneDrawInputs]:
        """Merge Stage-1 stack geometry with inherited furnace & silica laws.

        All internal pressures are hard-locked to ambient ``0 Pa`` and no
        outer jacket geometry is read from ``JacketTab``.
        """
        fields: dict = {}
        fields.update(self.parameter_tab.to_fields())
        fields.update(self.jacket_tab.to_fields())
        fields.update(self.cane_drawing_tab.to_process_fields())
        r0, R0, ring_pairs, n_cap = self.cane_drawing_tab.to_stack_geometry()
        nb = len(ring_pairs)
        cap_tab = self.capillaries_tab
        rings = tuple(
            RingSpec(
                Rc0=rc_o,
                rc0=rc_i,
                gamma_expr=cap_tab.gammaEdits[i].text().strip(),
                viscosity_expr=cap_tab.viscEdits[i].text().strip(),
            )
            for i, (rc_o, rc_i) in enumerate(ring_pairs)
        )
        cane_cfg = self.cane_drawing_tab.to_draw_inputs()
        fields["r0"] = r0
        fields["R0"] = R0
        fields["rings"] = rings
        fields["n_capillaries"] = n_cap
        fields["Tmax_C"] = 0.5 * (cane_cfg.Tmax_min_C + cane_cfg.Tmax_max_C)
        fields["Pcore"] = 0.0
        fields["Pcap"] = (0.0,) * nb
        return SimulationInputs(**fields), cane_cfg

    # -- worker orchestration ------------------------------------------------------
    def run_direct(self) -> None:
        if self._direct_worker is not None and self._direct_worker.isRunning():
            self.statusBar().showMessage("A computation is already running.")
            return
        inputs = self.build_inputs()
        self._direct_worker = SimulationWorker(inputs, parent=self)
        self.direct_tab.attach_worker(self._direct_worker)
        self.statusBar().showMessage("Direct computation running...")
        self._autosave()

    def run_optimization(self) -> None:
        if (
            self._optimization_worker is not None
            and self._optimization_worker.isRunning()
        ):
            self.statusBar().showMessage("An optimization is already running.")
            return
        inputs = self.build_inputs()
        opt = self.optimization_tab.to_inputs(inputs.nb_nested)
        self._optimization_worker = OptimizationWorker(
            inputs, opt, parent=self
        )
        self.optimization_tab.attach_worker(self._optimization_worker)
        self.statusBar().showMessage("Optimization running...")
        self._autosave()

    def run_cane_draw(self) -> None:
        if self._cane_worker is not None and self._cane_worker.isRunning():
            self.statusBar().showMessage("A cane drawing job is already running.")
            return
        inputs, cane_cfg = self.build_cane_inputs()
        self._cane_worker = CaneDrawWorker(inputs, cane_cfg, parent=self)
        self.cane_drawing_tab.attach_draw_worker(self._cane_worker)
        self.statusBar().showMessage("Solving cane draw Tmax...")
        self._autosave()

    def run_cane_sweep(self) -> None:
        if self._cane_worker is not None and self._cane_worker.isRunning():
            self.statusBar().showMessage("A cane drawing job is already running.")
            return
        inputs, cane_cfg = self.build_cane_inputs()
        sweep_cfg = self.cane_drawing_tab.to_sweep_inputs()
        self._cane_worker = CaneSweepWorker(
            inputs, cane_cfg, sweep_cfg, parent=self
        )
        self.cane_drawing_tab.attach_sweep_worker(self._cane_worker)
        self.statusBar().showMessage("Running cane drawing sweep...")
        self._autosave()

    def _on_cane_pull_stack(self) -> None:
        """Copy Stage-1 stack geometry from Cane & Stack into Cane Drawing."""
        try:
            stack, n_cap = self.scaling_tab.current_stack_for_draw()
        except (TypeError, ValueError) as exc:
            self.statusBar().showMessage(f"Cannot pull stack: {exc}")
            return
        self.cane_drawing_tab.apply_pulled_stack(stack, n_cap)
        self.statusBar().showMessage("Stack pulled into Cane Drawing.")

    def _on_cane_push_scaling(self, res: CaneDrawResult) -> None:
        """Push ODE-derived scaling factors back into Cane & Stack."""
        if res is None or not res.ok:
            return
        self.scaling_tab.apply_cane_draw_scaling(
            res.S_stack, res.S_ie_st, res.S_ce_st
        )
        self.tabs.setCurrentWidget(self.scaling_tab)
        self.statusBar().showMessage(
            "Cane Drawing scaling pushed to Cane & Stack."
        )

    def _on_direct_result(self, result) -> None:
        if result is not None and result.ok:
            self.statusBar().showMessage(
                f"Direct computation finished ({result.elapsed_s:.1f} s)."
            )

    def _on_apply_solution(self, solution: OptimizationResult) -> None:
        if solution is None or not solution.ok:
            return
        self.direct_tab.apply_process(
            solution.Tmax_C, solution.Pcore, solution.Pcap
        )
        if solution.result is not None:
            self.direct_tab.set_result(solution.result)
        self.tabs.setCurrentWidget(self.direct_tab)
        self.statusBar().showMessage(
            "Solved parameters applied to Direct Computation."
        )

    # -- cane & stack scaling bridge ----------------------------------------
    def _on_scaling_pull(self) -> None:
        """Read the solver tabs into the scaling tab (fiber -> cane)."""
        try:
            inputs = self.build_inputs()
            opt = self.optimization_tab.to_inputs(inputs.nb_nested)
            state = solver_inputs_to_scaling(
                inputs, opt, self.scaling_tab.coupling()
            )
        except (TypeError, ValueError):  # invalid intermediate state
            self.statusBar().showMessage(
                "Cannot pull scaling: fix invalid solver-tab values."
            )
            return
        self.scaling_tab.apply_pulled(state)
        self.statusBar().showMessage("Solver state pulled into Cane & Stack.")

    def _snapshot_solver_tabs(self) -> tuple:
        j = self.jacket_tab
        c = self.capillaries_tab
        o = self.optimization_tab
        return (
            j.D0Edit.text(),
            j.d0Edit.text(),
            c.ncapSpinBox.value(),
            c.nestedSpinBox.value(),
            tuple(e.text() for e in c.dcEdits),
            tuple(e.text() for e in c.dccEdits),
            o.tfEdit.text(),
            o.Dcf1Edit.text(),
            o.DcoreEdit.text(),
        )

    def _restore_solver_tabs(self, snapshot: tuple) -> None:
        j = self.jacket_tab
        c = self.capillaries_tab
        o = self.optimization_tab
        j.D0Edit.setText(snapshot[0])
        j.d0Edit.setText(snapshot[1])
        c.ncapSpinBox.setValue(snapshot[2])
        c.nestedSpinBox.setValue(snapshot[3])
        for edit, text in zip(c.dcEdits, snapshot[4], strict=False):
            edit.setText(text)
        for edit, text in zip(c.dccEdits, snapshot[5], strict=False):
            edit.setText(text)
        o.tfEdit.setText(snapshot[6])
        o.Dcf1Edit.setText(snapshot[7])
        o.DcoreEdit.setText(snapshot[8])

    def _on_scaling_push(self) -> None:
        """Apply the scaling handoff to the solver tabs (cane -> fiber).

        Transactional: the touched solver-tab widgets are snapshotted
        and restored -- with an error message -- when the pushed state
        fails solver-side validation (``inputs.validate()``,
        ``opt.validate()`` or ``compute_derived_targets()``).
        """
        try:
            handoff = self.scaling_tab.build_handoff()
        except (TypeError, ValueError):  # ScalingError subclasses ValueError
            self.statusBar().showMessage(
                "Cannot push scaling: incomplete or invalid cane/fiber."
            )
            return
        j = self.jacket_tab
        c = self.capillaries_tab
        o = self.optimization_tab
        snapshot = self._snapshot_solver_tabs()
        with self._batch_update():
            j.D0Edit.setText(f"{handoff.D0 * 1e3:.10g}")
            j.d0Edit.setText(f"{handoff.d0 * 1e3:.10g}")
            c.ncapSpinBox.setValue(handoff.n_cap)
            c.nestedSpinBox.setValue(len(handoff.D_c0))
            for edit, dc in zip(c.dcEdits, handoff.D_c0, strict=False):
                edit.setText(f"{dc * 1e3:.10g}")
            for edit, dcc in zip(c.dccEdits, handoff.d_c0, strict=False):
                edit.setText(f"{dcc * 1e3:.10g}")
            o.tfEdit.setText(f"{handoff.tf * 1e6:.10g}")
            o.Dcf1Edit.setText(f"{handoff.Dcf1 * 1e6:.10g}")
            o.DcoreEdit.setText(f"{handoff.Dcore * 1e6:.10g}")
            try:
                inputs = self.build_inputs()
                inputs.validate()
                opt = self.optimization_tab.to_inputs(inputs.nb_nested)
                opt.validate(inputs.nb_nested)
                compute_derived_targets(inputs, opt)
            except (TypeError, ValueError) as exc:
                self._restore_solver_tabs(snapshot)
                self.statusBar().showMessage(
                    f"Push rejected: {exc} Solver tabs restored."
                )
                return
        self.statusBar().showMessage("Scaling pushed to the solver tabs.")

    # -- config I/O --------------------------------------------------------------------
    def _on_load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load config", "", "HARF config (*.json)"
        )
        if path:
            self.load_config(path)

    def _on_save_config(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save config", "harf_config.json", "HARF config (*.json)"
        )
        if path:
            self.save_config(path)
            self._autosave()

    def _collect_ui_state(self) -> dict:
        """GUI-only values the dataclasses cannot round-trip.

        Captures every ring-aware text field (Capillaries ring
        geometry/laws, Direct ``Pcap i`` and Optimization ``Pcap i``
        bounds) for ALL 3 rings, so values typed while a ring is
        inactive survive closing, reopening and ``Nnested`` switches.
        """
        c, d, o = (
            self.capillaries_tab, self.direct_tab, self.optimization_tab
        )
        return {
            "ring_dc": [e.text() for e in c.dcEdits],
            "ring_dcc": [e.text() for e in c.dccEdits],
            "ring_gamma": [e.text() for e in c.gammaEdits],
            "ring_visc": [e.text() for e in c.viscEdits],
            "direct_pcap": [e.text() for e in d.pcapEdits],
            "optim_pcap_min": [e.text() for e in o.pcapMinEdits],
            "optim_pcap_max": [e.text() for e in o.pcapMaxEdits],
            "scaling": self.scaling_tab.collect_state(),
            "cane_drawing": self.cane_drawing_tab.collect_state(),
        }

    def _apply_ui_state(self, state: dict) -> None:
        """Restore ring-aware text fields captured by ``_collect_ui_state``."""
        if not state:
            return
        c, d, o = (
            self.capillaries_tab, self.direct_tab, self.optimization_tab
        )
        for key, edits in (
            ("ring_dc", c.dcEdits),
            ("ring_dcc", c.dccEdits),
            ("ring_gamma", c.gammaEdits),
            ("ring_visc", c.viscEdits),
            ("direct_pcap", d.pcapEdits),
            ("optim_pcap_min", o.pcapMinEdits),
            ("optim_pcap_max", o.pcapMaxEdits),
        ):
            for i, text in enumerate(state.get(key, [])[: len(edits)]):
                if isinstance(text, str):
                    edits[i].setText(text)
        scaling_state = state.get("scaling")
        if isinstance(scaling_state, dict):
            self.scaling_tab.apply_state(scaling_state)
        cane_state = state.get("cane_drawing")
        if isinstance(cane_state, dict):
            self.cane_drawing_tab.apply_state(cane_state)

    def load_config(self, path: str | Path) -> None:
        # Restored widget values must never look like user edits (and
        # so must never schedule a redundant autosave).
        self._loading_config = True
        try:
            inputs, opt = load_config_json(path)
            with self._batch_update():
                self.parameter_tab.apply_inputs(inputs)
                self.jacket_tab.apply_inputs(inputs)
                self.capillaries_tab.apply_inputs(inputs)
                self.direct_tab.apply_inputs(inputs)
                if opt is not None:
                    self.optimization_tab.apply_inputs(inputs, opt)
                self._apply_ui_state(read_ui_state(path))
            self.statusBar().showMessage(f"Config loaded from {path}.")
        finally:
            self._loading_config = False

    def save_config(self, path: str | Path) -> None:
        inputs = self.build_inputs()
        opt = self.optimization_tab.to_inputs(inputs.nb_nested)
        save_config_json(
            inputs, opt, path, ui_state=self._collect_ui_state()
        )
        self.statusBar().showMessage(f"Config saved to {path}.")

    def _schedule_autosave(self) -> None:
        """Debounce Cane & Stack edits into one delayed autosave."""
        if self._loading_config or self.config_path is None:
            return
        self._autosave_timer.start()

    def _on_about_to_quit(self) -> None:
        """Final save for non-closeEvent exits (Cmd+Q, ``quit()``)."""
        if self._closed:
            return
        self._closed = True
        self._autosave()
        self._disconnect_about_to_quit()

    def _disconnect_about_to_quit(self) -> None:
        app = getattr(self, "_about_to_quit_app", None)
        if app is None:
            return
        self._about_to_quit_app = None
        with contextlib.suppress(RuntimeError, TypeError):
            app.aboutToQuit.disconnect(self._on_about_to_quit)

    def _autosave(self) -> None:
        """Silently persist the session to the startup config path."""
        if self._autosave_timer.isActive():
            self._autosave_timer.stop()
        if self.config_path is None:
            return
        # Persistence must never crash the GUI (invalid edits, IO errors).
        try:
            inputs = self.build_inputs()
            opt = self.optimization_tab.to_inputs(inputs.nb_nested)
            save_config_json(
                inputs,
                opt,
                self.config_path,
                ui_state=self._collect_ui_state(),
            )
        except Exception:  # noqa: BLE001 - keep the GUI alive
            # Solver-tab validation failed: still try to persist the
            # GUI-only state (Cane & Stack, ring texts) by patching the
            # ui_state block of the existing config file in place.
            with contextlib.suppress(Exception):
                self._patch_ui_state_only()

    def _patch_ui_state_only(self) -> None:
        """Merge the current ``ui_state`` into the existing config file."""
        if self.config_path is None:
            return
        try:
            with open(self.config_path, encoding="utf-8") as fh:
                payload = json.load(fh)
        except (OSError, json.JSONDecodeError):
            payload = {}
        if not isinstance(payload, dict):
            payload = {}
        payload["ui_state"] = self._collect_ui_state()
        with open(self.config_path, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)

    def reset_defaults(self) -> None:
        nb = self.capillaries_tab.nb_nested
        inputs = default_simulation_inputs(nb)
        opt = default_optimization_inputs(nb)
        with self._batch_update():
            self.parameter_tab.apply_inputs(inputs)
            self.jacket_tab.apply_inputs(inputs)
            self.capillaries_tab.apply_inputs(inputs)
            self.direct_tab.apply_inputs(inputs)
            self.optimization_tab.apply_inputs(inputs, opt)
        self._autosave()
        self.statusBar().showMessage("Defaults restored.")

    # -- shutdown -------------------------------------------------------------------
    def closeEvent(self, event) -> None:  # (Qt override)
        # Close the update dialog first so its workers are joined
        # (closeEvent waits up to 5 s per worker) before this window
        # and its child QThreads are destroyed.
        if self._update_dialog is not None:
            self._update_dialog.close()
            self._update_dialog = None
        for worker in (
            self._direct_worker,
            self._optimization_worker,
            self._cane_worker,
        ):
            if worker is not None and worker.isRunning():
                worker.cancel()
                worker.wait(5000)
        if not self._closed:
            self._closed = True
            self._autosave()
        self._autosave_timer.stop()
        self._disconnect_about_to_quit()
        for canvas in (
            *self.findChildren(PlotCanvas),
            *self.findChildren(CrossSectionCanvas),
        ):
            canvas.cleanup()
        super().closeEvent(event)
