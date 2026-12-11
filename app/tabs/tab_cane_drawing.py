"""Tab 7: Ambient-pressure stack-to-cane drawing dynamics & comparison.

Models direct Stage-1 straight drawing of a stacking tube plus nested
capillaries (no outer jacket tube) with all internal pressures strictly
hard-locked to ambient (``Pcore = 0``, ``Pcap = 0``).  Solves the
furnace temperature ``Tmax*`` via 1D Brent root-finding to hit a target
draw-down ratio ``S_stack`` at fixed draw tension and feed speed,
reports emergent scaling factors ``(S_ie,st, S_ce,st,i)`` and predicted
cane dimensions in mm, runs 1D sweeps, compares structures side by side,
and bridges bidirectionally with the ``Cane & Stack`` tab.
"""

from __future__ import annotations

import contextlib
import csv
import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from app.theme import TEXT_MUTED
from app.widgets.axial_view_panel import (
    AxialViewPanel,
    ValueReadout,
    WorkerUiMixin,
    export_results_dialog,
    make_error_banner,
)
from app.widgets.no_wheel import install_no_wheel_filter
from app.widgets.plot_canvas import (
    CANE_AXIAL_VIEWS,
    CANE_SWEEP_VIEWS,
    SCALING_FACTORS_VIEW,
    TEMPERATURE_VIEW,
    PlotCanvas,
)
from app.widgets.scroll import wrap_scroll
from app.widgets.validators import (
    RatioBadge,
    make_double_edit,
    make_spin_box,
    read_double,
)
from app.workers import CaneDrawWorker, CaneSweepWorker
from src.models import (
    DEFAULT_CANE_FEED_MM_MIN,
    DEFAULT_CANE_S_STACK,
    DEFAULT_CANE_TENSION_G,
    DEFAULT_CANE_TMAX_MAX_C,
    DEFAULT_CANE_TMAX_MIN_C,
    MAX_NESTED_RINGS,
    CaneDrawInputs,
    CaneDrawResult,
    CaneSweepInputs,
    CaneSweepResult,
    SimulationInputs,
    grams_to_newtons,
    m_per_s_to_m_per_min,
    m_per_s_to_mm_per_min,
    m_to_mm,
    mm_per_min_to_m_per_s,
    mm_to_m,
    newtons_to_grams,
    r_contact_radius,
)
from src.scaling import StackGeometry, cane_to_stack, get_scaling_presets

__all__ = ["CaneDrawingTab"]

_SWEEP_PARAM_ITEMS: tuple[tuple[str, str], ...] = (
    ("Target S_stack", "S_stack"),
    ("Draw tension [g]", "tension"),
)
_SWEEP_LABEL_TO_KEY = dict(_SWEEP_PARAM_ITEMS)
_SWEEP_KEY_TO_LABEL = {k: lbl for lbl, k in _SWEEP_PARAM_ITEMS}

_COMPARE_HEADERS: tuple[str, ...] = (
    "Label",
    "n_cap",
    "Rings",
    "OD_st [mm]",
    "ID_st [mm]",
    "d_st,1 [mm]",
    "t_st,1 [mm]",
    "w0 [mm/min]",
    "tau [g]",
    "Tmax* [C]",
    "S_stack",
    "S_ie,st",
    "S_ce,st,1",
    "S_ce,st,2",
    "S_ce,st,3",
    "OD_c [mm]",
    "D_core,c [mm]",
    "max Rc1/Rc",
)


def _fmt_num(val: float | None, fmt: str = ".4g") -> str:
    if val is None or not isinstance(val, (int, float)):
        return "--"
    return format(float(val), fmt) if math.isfinite(float(val)) else "--"


def _set_cell(table: QTableWidget, row: int, col: int, text: str) -> None:
    item = table.item(row, col)
    if item is None:
        table.setItem(row, col, QTableWidgetItem(text))
    else:
        item.setText(text)


class CaneDrawingTab(WorkerUiMixin, QWidget):
    """Ambient-pressure stack-to-cane drawing tab."""

    run_requested = Signal()
    sweep_requested = Signal()
    pull_stack_requested = Signal()
    push_scaling_requested = Signal(object)  # CaneDrawResult
    result_ready = Signal(object)  # CaneDrawResult
    sweep_ready = Signal(object)  # CaneSweepResult
    state_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        install_no_wheel_filter()
        self._restoring = True
        self._result: CaneDrawResult | None = None
        self._sweep_result: CaneSweepResult | None = None
        self._worker: CaneDrawWorker | CaneSweepWorker | None = None
        self._last_inputs: SimulationInputs | None = None
        self._comparison_rows: list[dict] = []
        self._last_compare_sig: tuple | None = None

        seed_preset = get_scaling_presets()[2]
        seed_stack = cane_to_stack(
            seed_preset.cane,
            S_ie_st=1.0,
            S_ce_st=(1.0,) * len(seed_preset.cane.d_c),
            S_stack=DEFAULT_CANE_S_STACK,
        )

        # -- stack geometry [mm] (stacking tube + capillaries only) ---------
        self.pullStackButton = QPushButton("Pull from Cane & Stack")
        self.pullStackButton.setObjectName("btn_accent")
        self.pullStackButton.clicked.connect(self.pull_stack_requested.emit)

        self.structureLabelEdit = QLineEdit("Structure 1")
        self.structureLabelEdit.setToolTip(
            "Descriptive label stored when adding this structure to Comparison."
        )
        self.ncapSpinBox = make_spin_box(1, 12, seed_preset.cane.n_cap)
        self.nestedSpinBox = make_spin_box(1, MAX_NESTED_RINGS, 1)
        self.odStackEdit = make_double_edit(
            m_to_mm(seed_stack.OD_stack), 0.0, 1e3,
            tooltip="Stacking tube outer diameter OD_st [mm] (no over-jacket).",
        )
        self.idStackEdit = make_double_edit(
            m_to_mm(seed_stack.ID_stack), 0.0, 1e3,
            tooltip="Stacking tube inner bore diameter ID_st [mm].",
        )
        self.dstEdits: list[QLineEdit] = []
        self.tstEdits: list[QLineEdit] = []
        self.dstLabels: list[QLabel] = []
        self.tstLabels: list[QLabel] = []
        for i in range(MAX_NESTED_RINGS):
            d_mm = m_to_mm(seed_stack.d_st[i])
            t_mm = m_to_mm(seed_stack.t_st[i])
            self.dstEdits.append(
                make_double_edit(
                    d_mm, 0.0, 1e3,
                    tooltip=f"Stack ring-{i + 1} capillary bore d_st,{i + 1} [mm].",
                )
            )
            self.tstEdits.append(
                make_double_edit(
                    t_mm, 0.0, 1e3,
                    tooltip=f"Stack ring-{i + 1} capillary wall t_st,{i + 1} [mm].",
                )
            )
            self.dstLabels.append(QLabel(f"Cap {i + 1} bore d_st,{i + 1} [mm]"))
            self.tstLabels.append(QLabel(f"Cap {i + 1} wall t_st,{i + 1} [mm]"))

        self.stackRatioBadge = RatioBadge(
            "ID_st / OD_st", "Stacking tube bore-to-OD ratio (< 1)."
        )
        self.contactBadge = RatioBadge(
            "Rc01 / Rcontact",
            "Stack ring-1 outer radius over capillary packing contact radius.",
        )
        self.ringRatioBadges = [
            RatioBadge(
                f"d_st,{i + 1} / Dc_st,{i + 1}",
                f"Stack ring-{i + 1} bore-to-OD ratio.",
            )
            for i in range(MAX_NESTED_RINGS)
        ]
        self.nestedBadges = [
            RatioBadge(
                f"Dc_st,{i + 2} / d_st,{i + 1}",
                f"Ring-{i + 2} outer diameter over ring-{i + 1} bore.",
            )
            for i in range(MAX_NESTED_RINGS - 1)
        ]

        stack_box = QGroupBox("Stack geometry [mm] (no outer jacket)")
        sform = QFormLayout(stack_box)
        sform.addRow(self.pullStackButton)
        sform.addRow("Structure label", self.structureLabelEdit)
        sform.addRow("Capillaries (n_cap)", self.ncapSpinBox)
        sform.addRow("Nested rings", self.nestedSpinBox)
        sform.addRow("Stack tube OD_st [mm]", self.odStackEdit)
        sform.addRow("Stack tube ID_st [mm]", self.idStackEdit)
        for i in range(MAX_NESTED_RINGS):
            sform.addRow(self.dstLabels[i], self.dstEdits[i])
            sform.addRow(self.tstLabels[i], self.tstEdits[i])

        badge_row1 = QHBoxLayout()
        badge_row1.addWidget(self.stackRatioBadge)
        badge_row1.addWidget(self.contactBadge)
        badge_row1.addStretch(1)
        badge_row2 = QHBoxLayout()
        for badge in self.ringRatioBadges:
            badge_row2.addWidget(badge)
        badge_row2.addStretch(1)
        badge_row3 = QHBoxLayout()
        for badge in self.nestedBadges:
            badge_row3.addWidget(badge)
        badge_row3.addStretch(1)
        sform.addRow(badge_row1)
        sform.addRow(badge_row2)
        sform.addRow(badge_row3)

        # -- process & target (pure ambient draw) --------------------------
        self.sStackEdit = make_double_edit(
            DEFAULT_CANE_S_STACK, 1.0001, 1e4,
            tooltip="Target Stage-1 draw-down factor S_stack = sqrt(Vf / w0).",
        )
        self.tensionEdit = make_double_edit(
            DEFAULT_CANE_TENSION_G, 0.0, 1e9,
            tooltip="Fixed cane draw tension at z = L [g].",
        )
        self.feedSpeedEdit = make_double_edit(
            DEFAULT_CANE_FEED_MM_MIN, 0.0, 1e9,
            tooltip="Stack feed speed w0 [mm/min].",
        )
        self.tmaxMinEdit = make_double_edit(
            DEFAULT_CANE_TMAX_MIN_C, 0.0, 5000.0,
            tooltip="Lower furnace Tmax search bound [C].",
        )
        self.tmaxMaxEdit = make_double_edit(
            DEFAULT_CANE_TMAX_MAX_C, 0.0, 5000.0,
            tooltip="Upper furnace Tmax search bound [C].",
        )
        self.ambientNoteLabel = QLabel(
            "Pure ambient straight draw (Pcore = 0 mbar, Pcap = 0 mbar; "
            "no outer jacket). Furnace profile & silica material laws are "
            "inherited from Tabs 1-3."
        )
        self.ambientNoteLabel.setWordWrap(True)
        self.ambientNoteLabel.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px;"
        )

        proc_box = QGroupBox("Process & target (ambient draw)")
        pform = QFormLayout(proc_box)
        pform.addRow("Target S_stack", self.sStackEdit)
        pform.addRow("Draw tension [g]", self.tensionEdit)
        pform.addRow("Feed speed w0 [mm/min]", self.feedSpeedEdit)
        pform.addRow("Tmax min [C]", self.tmaxMinEdit)
        pform.addRow("Tmax max [C]", self.tmaxMaxEdit)
        pform.addRow(self.ambientNoteLabel)

        # -- run controls ---------------------------------------------------
        self.runButton = QPushButton("Solve Tmax")
        self.runButton.setObjectName("btn_primary")
        self.runButton.clicked.connect(self.run_requested.emit)
        self.cancelButton = QPushButton("Cancel")
        self.cancelButton.setObjectName("btn_danger")
        self.cancelButton.setEnabled(False)
        self.cancelButton.clicked.connect(self._on_cancel)
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.status_label = QLabel("Idle.")
        self.warn_banner = make_error_banner()

        run_row = QHBoxLayout()
        run_row.addWidget(self.runButton)
        run_row.addWidget(self.cancelButton)
        run_row.addStretch(1)

        # -- emergent scaling & predicted cane readouts ---------------------
        outputs_box = self._build_outputs_panel()

        self.pushScalingButton = QPushButton("Push scaling to Cane & Stack")
        self.pushScalingButton.setObjectName("btn_accent")
        self.pushScalingButton.setEnabled(False)
        self.pushScalingButton.clicked.connect(self._on_push_scaling)

        self.addCompareButton = QPushButton("Add to comparison")
        self.addCompareButton.setObjectName("btn_accent")
        self.addCompareButton.setEnabled(False)
        self.addCompareButton.clicked.connect(self.add_current_to_comparison)

        self.saveCsvButton = QPushButton("Save axial (.csv)")
        self.saveCsvButton.setObjectName("btn_export")
        self.saveCsvButton.clicked.connect(lambda: self._export_axial("csv"))

        self.saveTxtButton = QPushButton("Save axial (.txt)")
        self.saveTxtButton.setObjectName("btn_export")
        self.saveTxtButton.clicked.connect(lambda: self._export_axial("txt"))

        act_row1 = QHBoxLayout()
        act_row1.addWidget(self.pushScalingButton)
        act_row1.addWidget(self.addCompareButton)
        act_row2 = QHBoxLayout()
        act_row2.addWidget(self.saveCsvButton)
        act_row2.addWidget(self.saveTxtButton)
        act_row2.addStretch(1)

        # -- 1D parameter sweep controls -----------------------------------
        self.sweepParamCombo = QComboBox()
        for label, _key in _SWEEP_PARAM_ITEMS:
            self.sweepParamCombo.addItem(label)
        self.sweepStartEdit = make_double_edit(3.0, 0.0, 1e9)
        self.sweepStopEdit = make_double_edit(8.0, 0.0, 1e9)
        self.sweepPointsSpin = make_spin_box(2, 50, 7)
        self.runSweepButton = QPushButton("Run sweep")
        self.runSweepButton.setObjectName("btn_accent")
        self.runSweepButton.clicked.connect(self.sweep_requested.emit)

        sweep_box = QGroupBox("1D parameter sweep")
        swform = QFormLayout(sweep_box)
        swform.addRow("Sweep parameter", self.sweepParamCombo)
        swform.addRow("From", self.sweepStartEdit)
        swform.addRow("To", self.sweepStopEdit)
        swform.addRow("Points", self.sweepPointsSpin)
        swform.addRow(self.runSweepButton)

        # -- left pane ------------------------------------------------------
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(stack_box)
        left_layout.addWidget(proc_box)
        left_layout.addLayout(run_row)
        left_layout.addWidget(self.progress_bar)
        left_layout.addWidget(self.status_label)
        left_layout.addWidget(self.warn_banner)
        left_layout.addWidget(outputs_box)
        left_layout.addLayout(act_row1)
        left_layout.addLayout(act_row2)
        left_layout.addWidget(sweep_box)
        left_layout.addStretch(1)

        # -- right pane (3 sub-tabs) ---------------------------------------
        self.rightTabs = QTabWidget()

        self.viewPanel = AxialViewPanel(
            views=CANE_AXIAL_VIEWS,
            default_view=TEMPERATURE_VIEW,
            cane_mode=True,
        )
        self.viewCombo = self.viewPanel.viewCombo
        self.plotCanvas = self.viewPanel.plotCanvas
        self.crossSection = self.viewPanel.crossSection
        self.viewCombo.currentTextChanged.connect(self._on_view_changed)
        self.rightTabs.addTab(self.viewPanel, "Axial Dynamics")

        # Sub-tab 2: Parameter Sweep
        sweep_page = QWidget()
        sw_layout = QVBoxLayout(sweep_page)
        sw_header = QHBoxLayout()
        self.sweepViewCombo = QComboBox()
        self.sweepViewCombo.addItems(list(CANE_SWEEP_VIEWS))
        self.sweepViewCombo.currentTextChanged.connect(self._refresh_sweep_plot)
        self.exportSweepCsvButton = QPushButton("Export sweep (.csv)")
        self.exportSweepCsvButton.setObjectName("btn_export")
        self.exportSweepCsvButton.clicked.connect(self._export_sweep_csv)
        sw_header.addWidget(QLabel("Sweep view:"))
        sw_header.addWidget(self.sweepViewCombo)
        sw_header.addStretch(1)
        sw_header.addWidget(self.exportSweepCsvButton)
        self.sweepCanvas = PlotCanvas()
        self.sweepCanvas.clear("No sweep data yet — run a parameter sweep.")
        sw_layout.addLayout(sw_header)
        sw_layout.addWidget(self.sweepCanvas, stretch=1)
        self.rightTabs.addTab(sweep_page, "Parameter Sweep")

        # Sub-tab 3: Structure Comparison
        compare_page = QWidget()
        cmp_layout = QVBoxLayout(compare_page)
        cmp_bar = QHBoxLayout()
        self.removeCompareButton = QPushButton("Remove selected")
        self.removeCompareButton.clicked.connect(self.remove_selected_comparison)
        self.clearCompareButton = QPushButton("Clear all")
        self.clearCompareButton.clicked.connect(self.clear_comparison)
        self.exportCompareCsvButton = QPushButton("Export comparison (.csv)")
        self.exportCompareCsvButton.setObjectName("btn_export")
        self.exportCompareCsvButton.clicked.connect(self._export_comparison_csv)
        cmp_bar.addWidget(self.removeCompareButton)
        cmp_bar.addWidget(self.clearCompareButton)
        cmp_bar.addStretch(1)
        cmp_bar.addWidget(self.exportCompareCsvButton)

        self.comparisonTable = QTableWidget(0, len(_COMPARE_HEADERS))
        self.comparisonTable.setHorizontalHeaderLabels(list(_COMPARE_HEADERS))
        self.comparisonTable.verticalHeader().setVisible(False)
        self.comparisonTable.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self.comparisonTable.setSelectionMode(
            QAbstractItemView.SelectionMode.SingleSelection
        )
        self.comparisonTable.setEditTriggers(
            QAbstractItemView.EditTrigger.NoEditTriggers
        )

        self.compareCanvas = PlotCanvas()
        cmp_split = QSplitter(Qt.Orientation.Vertical)
        cmp_split.addWidget(self.comparisonTable)
        cmp_split.addWidget(self.compareCanvas)
        cmp_split.setStretchFactor(0, 1)
        cmp_split.setStretchFactor(1, 1)

        cmp_layout.addLayout(cmp_bar)
        cmp_layout.addWidget(cmp_split, stretch=1)
        self.rightTabs.addTab(compare_page, "Structure Comparison")

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(wrap_scroll(left))
        self.splitter.addWidget(self.rightTabs)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([430, 830])

        layout = QHBoxLayout(self)
        layout.addWidget(self.splitter)

        # -- signal wiring --------------------------------------------------
        self.ncapSpinBox.valueChanged.connect(self._on_geometry_edited)
        self.nestedSpinBox.valueChanged.connect(self._on_nested_changed)
        self.sweepParamCombo.currentTextChanged.connect(self._on_sweep_param)
        for edit in (
            self.structureLabelEdit,
            self.odStackEdit,
            self.idStackEdit,
            *self.dstEdits,
            *self.tstEdits,
            self.sStackEdit,
            self.tensionEdit,
            self.feedSpeedEdit,
            self.tmaxMinEdit,
            self.tmaxMaxEdit,
            self.sweepStartEdit,
            self.sweepStopEdit,
        ):
            edit.textChanged.connect(self._on_geometry_edited)
        self.sweepPointsSpin.valueChanged.connect(self._emit_state_changed)

        self._apply_nested_gating()
        self._update_badges()
        self._refresh_comparison_views()
        self._on_view_changed(self.viewCombo.currentText())
        self._restoring = False

    # -- panel builders -----------------------------------------------------
    def _build_outputs_panel(self) -> QGroupBox:
        box = QGroupBox("Emergent scaling & predicted cane")
        self.kpiTmax = ValueReadout("C")
        self.kpiVf = ValueReadout("m/min")
        self.kpiSStack = ValueReadout("")
        self.kpiSie = ValueReadout("")
        self.kpiSce = [ValueReadout("") for _ in range(MAX_NESTED_RINGS)]
        self.kpiOdc = ValueReadout("mm")
        self.kpiIdc = ValueReadout("mm")
        self.kpiDcoreC = ValueReadout("mm")
        self.kpiDc = [ValueReadout("mm") for _ in range(MAX_NESTED_RINGS)]
        self.kpiTc = [ValueReadout("mm") for _ in range(MAX_NESTED_RINGS)]
        self.maxContactBadge = RatioBadge(
            "max Rc1 / Rcontact",
            "Maximum axial Rc1/Rcontact during the cane draw.",
        )

        rows: list[tuple[str, ValueReadout]] = [
            ("Tmax* [C]", self.kpiTmax),
            ("Vf [m/min]", self.kpiVf),
            ("S_stack", self.kpiSStack),
            ("S_ie,st", self.kpiSie),
            ("OD_c [mm]", self.kpiOdc),
            ("ID_c [mm]", self.kpiIdc),
            ("D_core,c [mm]", self.kpiDcoreC),
        ]
        for i in range(MAX_NESTED_RINGS):
            rows.append((f"S_ce,st,{i + 1}", self.kpiSce[i]))
            rows.append((f"d_c,{i + 1} [mm]", self.kpiDc[i]))
            rows.append((f"t_c,{i + 1} [mm]", self.kpiTc[i]))

        grid = QGridLayout(box)
        grid.setContentsMargins(8, 4, 8, 6)
        grid.setHorizontalSpacing(10)
        grid.setVerticalSpacing(2)
        for idx, (name, readout) in enumerate(rows):
            r, c = divmod(idx, 2)
            lbl = QLabel(name)
            lbl.setStyleSheet(f"color: {TEXT_MUTED};")
            grid.addWidget(lbl, r, 2 * c, Qt.AlignVCenter)
            grid.addWidget(readout, r, 2 * c + 1)
        badge_row = (len(rows) + 1) // 2
        grid.addWidget(self.maxContactBadge, badge_row, 0, 1, 4)
        grid.setColumnStretch(1, 1)
        grid.setColumnStretch(3, 1)
        return box

    # -- gating & badges ----------------------------------------------------
    def _emit_state_changed(self, *_args) -> None:
        if not self._restoring:
            self.state_changed.emit()

    def _on_nested_changed(self, _val: int) -> None:
        self._apply_nested_gating()
        self._update_badges()
        self._emit_state_changed()

    def _on_geometry_edited(self, *_args) -> None:
        self._update_badges()
        self._emit_state_changed()

    def _on_sweep_param(self, label: str) -> None:
        if self._restoring:
            return
        key = _SWEEP_LABEL_TO_KEY.get(label, "S_stack")
        with contextlib.ExitStack() as stack:
            for edit in (self.sweepStartEdit, self.sweepStopEdit):
                edit.blockSignals(True)
                stack.callback(edit.blockSignals, False)
            if key == "S_stack":
                self.sweepStartEdit.setText("3")
                self.sweepStopEdit.setText("8")
            else:
                self.sweepStartEdit.setText("20")
                self.sweepStopEdit.setText("250")
        self._emit_state_changed()

    def _apply_nested_gating(self) -> None:
        nb = self.nb_nested
        for i in range(MAX_NESTED_RINGS):
            en = i < nb
            self.dstLabels[i].setEnabled(en)
            self.dstEdits[i].setEnabled(en)
            self.tstLabels[i].setEnabled(en)
            self.tstEdits[i].setEnabled(en)
            self.ringRatioBadges[i].setEnabled(en)
            self.kpiSce[i].setEnabled(en)
            self.kpiDc[i].setEnabled(en)
            self.kpiTc[i].setEnabled(en)
        for j, badge in enumerate(self.nestedBadges):
            badge.setEnabled(nb >= j + 2)

    def _update_badges(self) -> None:
        od = read_double(self.odStackEdit, 0.0)
        id_st = read_double(self.idStackEdit, 0.0)
        self.stackRatioBadge.set_ratio(id_st, od)
        nb = self.nb_nested
        n_cap = int(self.ncapSpinBox.value())
        deltas: list[float] = []
        ds: list[float] = []
        for i in range(MAX_NESTED_RINGS):
            d_i = read_double(self.dstEdits[i], 0.0)
            t_i = read_double(self.tstEdits[i], 0.0)
            delta_i = d_i + 2.0 * t_i
            ds.append(d_i)
            deltas.append(delta_i)
            self.ringRatioBadges[i].set_ratio(d_i, delta_i)
        r_contact = r_contact_radius(0.5 * id_st, n_cap) if id_st > 0.0 else 0.0
        self.contactBadge.set_ratio(0.5 * deltas[0], r_contact)
        for j, badge in enumerate(self.nestedBadges):
            if nb >= j + 2:
                badge.set_ratio(deltas[j + 1], ds[j])
            else:
                badge.reset()

    # -- worker lifecycle ---------------------------------------------------
    def attach_draw_worker(self, worker: CaneDrawWorker) -> None:
        self.runSweepButton.setEnabled(False)
        self._attach_worker_common(
            worker, self._on_draw_result, self._on_worker_error
        )

    def attach_sweep_worker(self, worker: CaneSweepWorker) -> None:
        self.runSweepButton.setEnabled(False)
        self._attach_worker_common(
            worker, self._on_sweep_result, self._on_worker_error
        )

    def _on_worker_finished(self) -> None:
        super()._on_worker_finished()
        self.runSweepButton.setEnabled(True)

    def _on_worker_error(self, message: str) -> None:
        self.status_label.setText("Error.")
        self.warn_banner.setText(message)
        self.warn_banner.show()

    def _on_draw_result(self, result: CaneDrawResult) -> None:
        self.set_result(result)
        self.result_ready.emit(result)

    def _on_sweep_result(self, sweep: CaneSweepResult) -> None:
        self.set_sweep_result(sweep)
        self.sweep_ready.emit(sweep)

    # -- result presentation ------------------------------------------------
    @property
    def result(self) -> CaneDrawResult | None:
        return self._result

    @property
    def sweep_result(self) -> CaneSweepResult | None:
        return self._sweep_result

    def set_result(self, result: CaneDrawResult | None) -> None:
        self._result = result
        sim = result.result if result is not None else None
        self._render_outputs(result)
        can_act = bool(result is not None and result.ok)
        self.pushScalingButton.setEnabled(can_act)
        self.addCompareButton.setEnabled(can_act)

        if result is not None and not result.ok:
            lines = [
                f"<b>Cane draw failed: {result.status.value}</b>",
                result.message,
                f"<i>Advice: {result.advice}</i>" if result.advice else "",
            ]
            self.warn_banner.setText("<br>".join(x for x in lines if x))
            self.warn_banner.show()
        else:
            self.warn_banner.hide()

        if (
            result is not None
            and result.ok
            and self.viewCombo.currentText() == TEMPERATURE_VIEW
        ):
            self.viewCombo.setCurrentText(SCALING_FACTORS_VIEW)
        else:
            self._on_view_changed(self.viewCombo.currentText())
        self._last_inputs = sim.inputs if sim is not None else self._last_inputs

    def set_sweep_result(self, sweep: CaneSweepResult | None) -> None:
        self._sweep_result = sweep
        if sweep is not None and not sweep.ok:
            self.warn_banner.setText(f"<b>Sweep:</b> {sweep.message}")
            self.warn_banner.show()
        elif sweep is not None:
            self.warn_banner.hide()
            self.status_label.setText(sweep.message)
        self._refresh_sweep_plot()
        if sweep is not None and len(sweep.values) > 0:
            self.rightTabs.setCurrentIndex(1)

    def _render_outputs(self, res: CaneDrawResult | None) -> None:
        all_cards = (
            self.kpiTmax, self.kpiVf, self.kpiSStack, self.kpiSie,
            self.kpiOdc, self.kpiIdc, self.kpiDcoreC,
            *self.kpiSce, *self.kpiDc, *self.kpiTc,
        )
        if res is None or res.result is None or len(res.result.z) == 0:
            for card in all_cards:
                card.reset()
            self.maxContactBadge.reset()
            return
        sim = res.result
        self.kpiTmax.set_data(_fmt_num(res.Tmax_C, ".2f"))
        self.kpiVf.set_data(_fmt_num(m_per_s_to_m_per_min(sim.w[-1]), ".3f"))
        self.kpiSStack.set_data(_fmt_num(res.S_stack, ".4f"))
        self.kpiSie.set_data(_fmt_num(res.S_ie_st, ".4f"))
        self.kpiOdc.set_data(_fmt_num(m_to_mm(res.OD_c), ".4g"))
        self.kpiIdc.set_data(_fmt_num(m_to_mm(res.ID_c), ".4g"))
        self.kpiDcoreC.set_data(_fmt_num(m_to_mm(res.D_core_c), ".4g"))
        for i in range(MAX_NESTED_RINGS):
            if i < len(res.S_ce_st):
                self.kpiSce[i].set_data(_fmt_num(res.S_ce_st[i], ".4f"))
            else:
                self.kpiSce[i].reset()
            if i < len(res.d_c):
                self.kpiDc[i].set_data(_fmt_num(m_to_mm(res.d_c[i]), ".4g"))
            else:
                self.kpiDc[i].reset()
            if i < len(res.t_c):
                self.kpiTc[i].set_data(_fmt_num(m_to_mm(res.t_c[i]), ".4g"))
            else:
                self.kpiTc[i].reset()
        max_rc = sim.max_rc1_over_rcontact
        if max_rc is not None:
            self.maxContactBadge.set_ratio(max_rc, 1.0)
        else:
            self.maxContactBadge.reset()

    # -- views & comparison -------------------------------------------------
    def _on_view_changed(self, view: str) -> None:
        sim = self._result.result if self._result is not None else None
        self.viewPanel.show_view(
            view,
            sim,
            self._last_inputs,
            "No data yet — click 'Solve Tmax'.",
        )

    def refresh_pre_run_profile(self, inputs: SimulationInputs) -> None:
        sim = self._result.result if self._result is not None else None
        if self.viewPanel.refresh_pre_run_profile(
            inputs, has_result=sim is not None
        ):
            self._last_inputs = inputs

    def _refresh_sweep_plot(self, *_args) -> None:
        self.sweepCanvas.plot_cane_sweep(
            self._sweep_result, self.sweepViewCombo.currentText()
        )

    def add_current_to_comparison(self) -> None:
        res = self._result
        if res is None or not res.ok or res.result is None:
            return
        sim = res.result
        inp = sim.inputs
        g = float(getattr(inp, "g", 9.81))
        label = self.structureLabelEdit.text().strip() or (
            f"Struct {len(self._comparison_rows) + 1}"
        )
        row = {
            "label": label,
            "n_cap": int(inp.n_capillaries),
            "nb_nested": int(inp.nb_nested),
            "OD_st_mm": float(m_to_mm(2.0 * inp.R0)),
            "ID_st_mm": float(m_to_mm(2.0 * inp.r0)),
            "d_st1_mm": float(m_to_mm(2.0 * inp.rings[0].rc0)),
            "t_st1_mm": float(
                m_to_mm(inp.rings[0].Rc0 - inp.rings[0].rc0)
            ),
            "w0_mm_min": float(m_per_s_to_mm_per_min(inp.w0)),
            "tension_g": float(newtons_to_grams(inp.tension, g=g)),
            "Tmax_C": float(res.Tmax_C),
            "S_stack": float(res.S_stack),
            "S_ie_st": float(res.S_ie_st),
            "S_ce_st": [float(v) for v in res.S_ce_st],
            "OD_c_mm": float(m_to_mm(res.OD_c)),
            "D_core_c_mm": float(m_to_mm(res.D_core_c)),
            "max_rc1_rc": (
                float(sim.max_rc1_over_rcontact)
                if sim.max_rc1_over_rcontact is not None
                else math.nan
            ),
        }
        self._comparison_rows.append(row)
        self._refresh_comparison_views()
        self._emit_state_changed()

    def remove_selected_comparison(self) -> None:
        idx = self.comparisonTable.currentRow()
        if 0 <= idx < len(self._comparison_rows):
            self._comparison_rows.pop(idx)
            self._refresh_comparison_views()
            self._emit_state_changed()

    def clear_comparison(self) -> None:
        if not self._comparison_rows:
            return
        self._comparison_rows.clear()
        self._refresh_comparison_views()
        self._emit_state_changed()

    def _refresh_comparison_views(self) -> None:
        table = self.comparisonTable
        table.setRowCount(len(self._comparison_rows))
        for r, row in enumerate(self._comparison_rows):
            sce = row.get("S_ce_st", ())
            cells = (
                str(row.get("label", "")),
                str(row.get("n_cap", "--")),
                str(row.get("nb_nested", "--")),
                _fmt_num(row.get("OD_st_mm"), ".4g"),
                _fmt_num(row.get("ID_st_mm"), ".4g"),
                _fmt_num(row.get("d_st1_mm"), ".4g"),
                _fmt_num(row.get("t_st1_mm"), ".4g"),
                _fmt_num(row.get("w0_mm_min"), ".4g"),
                _fmt_num(row.get("tension_g"), ".4g"),
                _fmt_num(row.get("Tmax_C"), ".2f"),
                _fmt_num(row.get("S_stack"), ".4f"),
                _fmt_num(row.get("S_ie_st"), ".4f"),
                _fmt_num(sce[0] if len(sce) > 0 else None, ".4f"),
                _fmt_num(sce[1] if len(sce) > 1 else None, ".4f"),
                _fmt_num(sce[2] if len(sce) > 2 else None, ".4f"),
                _fmt_num(row.get("OD_c_mm"), ".4g"),
                _fmt_num(row.get("D_core_c_mm"), ".4g"),
                _fmt_num(row.get("max_rc1_rc"), ".4f"),
            )
            for c, txt in enumerate(cells):
                _set_cell(table, r, c, txt)
        self.compareCanvas.plot_cane_comparison(self._comparison_rows)

    # -- bridges & exports --------------------------------------------------
    def _on_push_scaling(self) -> None:
        if self._result is not None and self._result.ok:
            self.push_scaling_requested.emit(self._result)

    def apply_pulled_stack(self, stack: StackGeometry, n_cap: int) -> None:
        """Populate stack geometry from ``Cane & Stack``."""
        with contextlib.ExitStack() as ctx:
            for w in (
                self.ncapSpinBox,
                self.nestedSpinBox,
                self.odStackEdit,
                self.idStackEdit,
                self.sStackEdit,
                *self.dstEdits,
                *self.tstEdits,
            ):
                w.blockSignals(True)
                ctx.callback(w.blockSignals, False)
            nb = max(1, min(len(stack.d_st), MAX_NESTED_RINGS))
            self.ncapSpinBox.setValue(int(n_cap))
            self.nestedSpinBox.setValue(nb)
            self.odStackEdit.setText(f"{m_to_mm(stack.OD_stack):.10g}")
            self.idStackEdit.setText(f"{m_to_mm(stack.ID_stack):.10g}")
            self.sStackEdit.setText(f"{float(stack.S_stack):.10g}")
            for i in range(nb):
                self.dstEdits[i].setText(f"{m_to_mm(stack.d_st[i]):.10g}")
                self.tstEdits[i].setText(f"{m_to_mm(stack.t_st[i]):.10g}")
        self._apply_nested_gating()
        self._update_badges()
        self.status_label.setText(
            f"Pulled stack from Cane & Stack (S_stack = {stack.S_stack:.4g})."
        )
        self._emit_state_changed()

    def _export_axial(self, fmt: str) -> None:
        sim = self._result.result if self._result is not None else None
        export_results_dialog(
            self,
            sim,
            f"cane_drawing_axial.{fmt}",
            "Save cane drawing axial results",
            self.status_label,
            fmt,
            get_save_file_name=QFileDialog.getSaveFileName,
        )

    def _export_sweep_csv(self) -> None:
        sw = self._sweep_result
        if sw is None or len(sw.values) == 0:
            self.status_label.setText("No sweep data to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save cane sweep",
            "cane_drawing_sweep.csv",
            "CSV files (*.csv)",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                nb = len(sw.S_ce_st)
                header = [
                    sw.parameter, "status", "Tmax_C", "S_stack", "S_ie_st",
                    *[f"S_ce_st_{i + 1}" for i in range(nb)],
                    "OD_c_mm", "max_Rc1_over_Rcontact",
                ]
                writer.writerow(header)
                for k, val in enumerate(sw.values):
                    row = [
                        float(val),
                        sw.statuses[k].value if k < len(sw.statuses) else "",
                        float(sw.Tmax_C[k]),
                        float(sw.S_stack[k]),
                        float(sw.S_ie_st[k]),
                        *[float(arr[k]) for arr in sw.S_ce_st],
                        float(m_to_mm(sw.OD_c[k]))
                        if math.isfinite(float(sw.OD_c[k])) else math.nan,
                        float(sw.max_contact[k]),
                    ]
                    writer.writerow(row)
        except OSError as exc:
            self.status_label.setText(f"Sweep export failed: {exc}")
            return
        self.status_label.setText(f"Sweep saved to {path}")

    def _export_comparison_csv(self) -> None:
        if not self._comparison_rows:
            self.status_label.setText("No comparison rows to export yet.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            "Save structure comparison",
            "cane_structure_comparison.csv",
            "CSV files (*.csv)",
        )
        if not path:
            return
        try:
            with open(path, "w", newline="", encoding="utf-8") as fh:
                writer = csv.writer(fh)
                writer.writerow(list(_COMPARE_HEADERS))
                for r in range(self.comparisonTable.rowCount()):
                    writer.writerow([
                        self.comparisonTable.item(r, c).text()
                        if self.comparisonTable.item(r, c) is not None
                        else ""
                        for c in range(len(_COMPARE_HEADERS))
                    ])
        except OSError as exc:
            self.status_label.setText(f"Comparison export failed: {exc}")
            return
        self.status_label.setText(f"Comparison saved to {path}")

    # -- data exchange & persistence ---------------------------------------
    @property
    def nb_nested(self) -> int:
        return int(self.nestedSpinBox.value())

    def to_stack_geometry(
        self,
    ) -> tuple[float, float, tuple[tuple[float, float], ...], int]:
        """Return ``(r0_m, R0_m, ((Rc0, rc0), ...), n_cap)`` in SI radii."""
        nb = self.nb_nested
        R0 = 0.5 * mm_to_m(read_double(self.odStackEdit, 0.0))
        r0 = 0.5 * mm_to_m(read_double(self.idStackEdit, 0.0))
        rings = tuple(
            (
                0.5 * mm_to_m(
                    read_double(self.dstEdits[i], 0.0)
                    + 2.0 * read_double(self.tstEdits[i], 0.0)
                ),
                0.5 * mm_to_m(read_double(self.dstEdits[i], 0.0)),
            )
            for i in range(nb)
        )
        return r0, R0, rings, int(self.ncapSpinBox.value())

    def to_process_fields(self) -> dict:
        """Return ``w0`` [m/s] and ``tension`` [N] for the cane draw."""
        return {
            "w0": mm_per_min_to_m_per_s(
                read_double(self.feedSpeedEdit, DEFAULT_CANE_FEED_MM_MIN)
            ),
            "tension": grams_to_newtons(
                read_double(self.tensionEdit, DEFAULT_CANE_TENSION_G)
            ),
        }

    def to_draw_inputs(self) -> CaneDrawInputs:
        """Build :class:`CaneDrawInputs` from current process fields."""
        return CaneDrawInputs(
            S_stack_target=read_double(self.sStackEdit, DEFAULT_CANE_S_STACK),
            Tmax_min_C=read_double(
                self.tmaxMinEdit, DEFAULT_CANE_TMAX_MIN_C
            ),
            Tmax_max_C=read_double(
                self.tmaxMaxEdit, DEFAULT_CANE_TMAX_MAX_C
            ),
        )

    def to_sweep_inputs(self) -> CaneSweepInputs:
        """Build :class:`CaneSweepInputs` (converting tension g -> N)."""
        param = _SWEEP_LABEL_TO_KEY.get(
            self.sweepParamCombo.currentText(), "S_stack"
        )
        start = read_double(self.sweepStartEdit, 0.0)
        stop = read_double(self.sweepStopEdit, 0.0)
        if param == "tension":
            start = grams_to_newtons(start)
            stop = grams_to_newtons(stop)
        return CaneSweepInputs(
            parameter=param,
            start=start,
            stop=stop,
            n_points=int(self.sweepPointsSpin.value()),
        )

    def collect_state(self) -> dict:
        """Capture tab state for ``ui_state['cane_drawing']`` persistence."""
        return {
            "label": self.structureLabelEdit.text(),
            "ncap": int(self.ncapSpinBox.value()),
            "nested": int(self.nestedSpinBox.value()),
            "od_st": self.odStackEdit.text(),
            "id_st": self.idStackEdit.text(),
            "d_st": [e.text() for e in self.dstEdits],
            "t_st": [e.text() for e in self.tstEdits],
            "s_stack": self.sStackEdit.text(),
            "tension": self.tensionEdit.text(),
            "feed_speed": self.feedSpeedEdit.text(),
            "tmax_min": self.tmaxMinEdit.text(),
            "tmax_max": self.tmaxMaxEdit.text(),
            "sweep_param": _SWEEP_LABEL_TO_KEY.get(
                self.sweepParamCombo.currentText(), "S_stack"
            ),
            "sweep_start": self.sweepStartEdit.text(),
            "sweep_stop": self.sweepStopEdit.text(),
            "sweep_points": int(self.sweepPointsSpin.value()),
            "comparison_rows": list(self._comparison_rows),
        }

    def apply_state(self, state: dict) -> None:
        """Restore tab state captured by :meth:`collect_state`."""
        if not isinstance(state, dict):
            return
        self._restoring = True
        try:
            with contextlib.ExitStack() as ctx:
                widgets = (
                    self.structureLabelEdit, self.ncapSpinBox,
                    self.nestedSpinBox, self.odStackEdit, self.idStackEdit,
                    *self.dstEdits, *self.tstEdits, self.sStackEdit,
                    self.tensionEdit, self.feedSpeedEdit, self.tmaxMinEdit,
                    self.tmaxMaxEdit, self.sweepParamCombo,
                    self.sweepStartEdit, self.sweepStopEdit,
                    self.sweepPointsSpin,
                )
                for w in widgets:
                    w.blockSignals(True)
                    ctx.callback(w.blockSignals, False)

                if isinstance(state.get("label"), str):
                    self.structureLabelEdit.setText(state["label"])
                if isinstance(state.get("ncap"), int):
                    self.ncapSpinBox.setValue(int(state["ncap"]))
                if isinstance(state.get("nested"), int):
                    self.nestedSpinBox.setValue(
                        max(1, min(int(state["nested"]), MAX_NESTED_RINGS))
                    )
                for key, edit in (
                    ("od_st", self.odStackEdit),
                    ("id_st", self.idStackEdit),
                    ("s_stack", self.sStackEdit),
                    ("tension", self.tensionEdit),
                    ("feed_speed", self.feedSpeedEdit),
                    ("tmax_min", self.tmaxMinEdit),
                    ("tmax_max", self.tmaxMaxEdit),
                    ("sweep_start", self.sweepStartEdit),
                    ("sweep_stop", self.sweepStopEdit),
                ):
                    if isinstance(state.get(key), str):
                        edit.setText(state[key])
                for key, edits in (
                    ("d_st", self.dstEdits),
                    ("t_st", self.tstEdits),
                ):
                    for i, txt in enumerate(state.get(key, [])[: len(edits)]):
                        if isinstance(txt, str):
                            edits[i].setText(txt)
                sw_param = state.get("sweep_param")
                if sw_param in _SWEEP_KEY_TO_LABEL:
                    self.sweepParamCombo.setCurrentText(
                        _SWEEP_KEY_TO_LABEL[sw_param]
                    )
                if isinstance(state.get("sweep_points"), int):
                    self.sweepPointsSpin.setValue(int(state["sweep_points"]))
                rows = state.get("comparison_rows")
                if isinstance(rows, list):
                    self._comparison_rows = [
                        dict(r) for r in rows if isinstance(r, dict)
                    ]
            self._apply_nested_gating()
            self._update_badges()
            self._refresh_comparison_views()
        finally:
            self._restoring = False

    # -- helpers for tests --------------------------------------------------
    def status_text(self) -> str:
        return self.status_label.text()

    def banner_visible(self) -> bool:
        return self.warn_banner.isVisibleTo(self)

    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()
