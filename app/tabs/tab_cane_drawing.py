"""Tab 7: Minimal stack-to-cane drawing solver with selectable top-end BCs.

Models direct Stage-1 straight drawing of a stacking tube plus nested
capillaries (no outer jacket tube, no active gas pressure feed) with
selectable top-end gas boundary conditions for the central core and the
nested capillaries (``Open``, ``Top blocked``, or ``Both ends sealed``).
Solves the furnace temperature ``Tmax*`` (and self-generated internal
pressures) to hit a target draw-down ratio ``S_stack`` at fixed draw
tension and feed speed, reports emergent scaling factors
``(S_ie,st, S_ce,st,i)`` and predicted cane dimensions in mm, renders
axial views using the same single-panel plotting scheme as the
Optimization tab, and bridges bidirectionally with ``Cane & Stack``.
"""

from __future__ import annotations

import contextlib
import math

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.theme import TEXT_MUTED
from app.widgets.axial_view_panel import (
    AxialViewPanel,
    ValueReadout,
    WorkerUiMixin,
    make_error_banner,
)
from app.widgets.no_wheel import install_no_wheel_filter
from app.widgets.plot_canvas import (
    CANE_AXIAL_VIEWS,
    SCALING_FACTORS_VIEW,
    TEMPERATURE_VIEW,
)
from app.widgets.scroll import wrap_scroll
from app.widgets.validators import (
    RatioBadge,
    make_double_edit,
    make_spin_box,
    read_double,
)
from app.workers import CaneDrawWorker
from src.models import (
    DEFAULT_CANE_FEED_MM_MIN,
    DEFAULT_CANE_L_CANE_M,
    DEFAULT_CANE_S_STACK,
    DEFAULT_CANE_TENSION_G,
    DEFAULT_CANE_TMAX_MAX_C,
    DEFAULT_CANE_TMAX_MIN_C,
    MAX_NESTED_RINGS,
    CaneDrawInputs,
    CaneDrawResult,
    ChannelTopBC,
    SimulationInputs,
    grams_to_newtons,
    m_per_s_to_m_per_min,
    m_to_mm,
    mm_per_min_to_m_per_s,
    mm_to_m,
    pa_to_mbar,
    r_contact_radius,
)
from src.scaling import StackGeometry, cane_to_stack, get_scaling_presets

__all__ = ["CaneDrawingTab"]

_CORE_BC_OPTIONS: tuple[tuple[str, ChannelTopBC], ...] = (
    ("Open (ambient, P = 0)", ChannelTopBC.OPEN),
    ("Top blocked (open bottom)", ChannelTopBC.TOP_BLOCKED),
    ("Both ends sealed (S_ie = 1)", ChannelTopBC.BOTH_SEALED),
)
_CAP_BC_OPTIONS: tuple[tuple[str, ChannelTopBC], ...] = (
    ("Open (ambient, P = 0)", ChannelTopBC.OPEN),
    ("Top blocked (open bottom)", ChannelTopBC.TOP_BLOCKED),
    ("Both ends sealed (S_ce = 1)", ChannelTopBC.BOTH_SEALED),
)


def _fmt_num(val: float | None, fmt: str = ".4g") -> str:
    if val is None or not isinstance(val, (int, float)):
        return "--"
    return format(float(val), fmt) if math.isfinite(float(val)) else "--"


class CaneDrawingTab(WorkerUiMixin, QWidget):
    """Minimal ambient-pressure stack-to-cane drawing tab."""

    run_requested = Signal()
    pull_stack_requested = Signal()
    push_scaling_requested = Signal(object)  # CaneDrawResult
    result_ready = Signal(object)  # CaneDrawResult
    state_changed = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        install_no_wheel_filter()
        self._restoring = True
        self._result: CaneDrawResult | None = None
        self._worker: CaneDrawWorker | None = None
        self._last_inputs: SimulationInputs | None = None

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
        badge_row2.addWidget(self.ringRatioBadges[0])
        badge_row2.addWidget(self.ringRatioBadges[1])
        badge_row2.addStretch(1)
        badge_row3 = QHBoxLayout()
        badge_row3.addWidget(self.ringRatioBadges[2])
        badge_row3.addWidget(self.nestedBadges[0])
        badge_row3.addStretch(1)
        badge_row4 = QHBoxLayout()
        badge_row4.addWidget(self.nestedBadges[1])
        badge_row4.addStretch(1)
        sform.addRow(badge_row1)
        sform.addRow(badge_row2)
        sform.addRow(badge_row3)
        sform.addRow(badge_row4)

        # -- process & target (straight draw with selectable end BCs) -------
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
        self.coreBcCombo = QComboBox()
        for label, bc in _CORE_BC_OPTIONS:
            self.coreBcCombo.addItem(label, bc)
        self.coreBcCombo.setToolTip(
            "Top-end gas boundary condition of the stacking tube central core."
        )
        self.capBcCombo = QComboBox()
        for label, bc in _CAP_BC_OPTIONS:
            self.capBcCombo.addItem(label, bc)
        self.capBcCombo.setToolTip(
            "Top-end gas boundary condition shared across all nested "
            "capillary rings."
        )
        self.lCaneLabel = QLabel("Hanging cane L_cane [m]")
        self.lCaneEdit = make_double_edit(
            DEFAULT_CANE_L_CANE_M, 0.0, 1e3,
            tooltip=(
                "Hanging cane length L_cane [m] below the furnace exit "
                "(used when core or capillaries are Top blocked)."
            ),
        )
        self.ambientNoteLabel = QLabel("")
        self.ambientNoteLabel.setWordWrap(True)
        self.ambientNoteLabel.setStyleSheet(
            f"color: {TEXT_MUTED}; font-size: 11px;"
        )

        proc_box = QGroupBox("Process && target")
        pform = QFormLayout(proc_box)
        pform.addRow("Target S_stack", self.sStackEdit)
        pform.addRow("Draw tension [g]", self.tensionEdit)
        pform.addRow("Feed speed w0 [mm/min]", self.feedSpeedEdit)
        pform.addRow("Tmax min [C]", self.tmaxMinEdit)
        pform.addRow("Tmax max [C]", self.tmaxMaxEdit)
        pform.addRow("Core top end", self.coreBcCombo)
        pform.addRow("Capillaries top end", self.capBcCombo)
        pform.addRow(self.lCaneLabel, self.lCaneEdit)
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

        # -- solved Tmax & emergent scaling readouts ------------------------
        outputs_box = self._build_outputs_panel()

        self.pushScalingButton = QPushButton("Push scaling to Cane & Stack")
        self.pushScalingButton.setObjectName("btn_accent")
        self.pushScalingButton.setEnabled(False)
        self.pushScalingButton.clicked.connect(self._on_push_scaling)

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
        left_layout.addWidget(self.pushScalingButton)
        left_layout.addStretch(1)

        # -- right pane (same single-panel plotting scheme as Optimization) -
        self.viewPanel = AxialViewPanel(
            views=CANE_AXIAL_VIEWS,
            default_view=TEMPERATURE_VIEW,
            cane_mode=True,
        )
        self.viewCombo = self.viewPanel.viewCombo
        self.plotCanvas = self.viewPanel.plotCanvas
        self.crossSection = self.viewPanel.crossSection
        self.view_stack = self.viewPanel.view_stack
        self.viewCombo.currentTextChanged.connect(self._on_view_changed)

        self.splitter = QSplitter(Qt.Orientation.Horizontal)
        self.splitter.addWidget(wrap_scroll(left))
        self.splitter.addWidget(self.viewPanel)
        self.splitter.setStretchFactor(0, 0)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([450, 810])

        layout = QHBoxLayout(self)
        layout.addWidget(self.splitter)

        # -- signal wiring --------------------------------------------------
        self.ncapSpinBox.valueChanged.connect(self._on_geometry_edited)
        self.nestedSpinBox.valueChanged.connect(self._on_nested_changed)
        self.coreBcCombo.currentIndexChanged.connect(self._on_bc_changed)
        self.capBcCombo.currentIndexChanged.connect(self._on_bc_changed)
        for edit in (
            self.odStackEdit,
            self.idStackEdit,
            *self.dstEdits,
            *self.tstEdits,
            self.sStackEdit,
            self.tensionEdit,
            self.feedSpeedEdit,
            self.tmaxMinEdit,
            self.tmaxMaxEdit,
            self.lCaneEdit,
        ):
            edit.textChanged.connect(self._on_geometry_edited)

        self._apply_nested_gating()
        self._apply_bc_gating()
        self._update_badges()
        self._on_view_changed(self.viewCombo.currentText())
        self._restoring = False

    # -- panel builders -----------------------------------------------------
    def _build_outputs_panel(self) -> QGroupBox:
        box = QGroupBox("Solved Tmax && emergent scaling")
        self.kpiTmax = ValueReadout("C")
        self.kpiVf = ValueReadout("m/min")
        self.kpiSStack = ValueReadout("")
        self.kpiSie = ValueReadout("")
        self.kpiPcore0 = ValueReadout("mbar")
        self.kpiSce = [ValueReadout("") for _ in range(MAX_NESTED_RINGS)]
        self.kpiPcap0 = [ValueReadout("mbar") for _ in range(MAX_NESTED_RINGS)]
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
            ("p_core [mbar]", self.kpiPcore0),
            ("OD_c [mm]", self.kpiOdc),
            ("ID_c [mm]", self.kpiIdc),
            ("D_core,c [mm]", self.kpiDcoreC),
        ]
        for i in range(MAX_NESTED_RINGS):
            rows.append((f"S_ce,st,{i + 1}", self.kpiSce[i]))
            rows.append((f"p_cap,{i + 1} [mbar]", self.kpiPcap0[i]))
            rows.append((f"d_c,{i + 1} [mm]", self.kpiDc[i]))
            rows.append((f"t_c,{i + 1} [mm]", self.kpiTc[i]))

        grid = QGridLayout(box)
        grid.setContentsMargins(6, 4, 6, 6)
        grid.setHorizontalSpacing(6)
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

    def _on_bc_changed(self, _idx: int) -> None:
        self._apply_bc_gating()
        self._emit_state_changed()

    def _apply_bc_gating(self) -> None:
        core_bc = self.core_bc
        cap_bc = self.cap_bc
        needs_l = (
            core_bc == ChannelTopBC.TOP_BLOCKED
            or cap_bc == ChannelTopBC.TOP_BLOCKED
        )
        self.lCaneLabel.setEnabled(needs_l)
        self.lCaneEdit.setEnabled(needs_l)
        if core_bc == ChannelTopBC.OPEN and cap_bc == ChannelTopBC.OPEN:
            note = (
                "Ambient straight draw (P = 0 mbar; no outer jacket). "
                "Furnace profile & silica laws inherited from Tabs 1-3."
            )
        elif needs_l:
            note = (
                "Top-blocked Poiseuille + thermal-expansion self-pressurization "
                "(no active gas feed; no outer jacket). "
                "Furnace profile & silica laws inherited from Tabs 1-3."
            )
        else:
            note = (
                "Both-ends-sealed steady equilibrium (no active gas feed; "
                "no outer jacket). Furnace profile & silica laws inherited "
                "from Tabs 1-3."
            )
        self.ambientNoteLabel.setText(note)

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
            self.kpiPcap0[i].setEnabled(en)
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
        self._attach_worker_common(
            worker, self._on_draw_result, self._on_worker_error
        )

    def _on_worker_error(self, message: str) -> None:
        self.status_label.setText("Error.")
        self.warn_banner.setText(message)
        self.warn_banner.show()

    def _on_draw_result(self, result: CaneDrawResult) -> None:
        self.set_result(result)
        self.result_ready.emit(result)

    # -- result presentation ------------------------------------------------
    @property
    def result(self) -> CaneDrawResult | None:
        return self._result

    def set_result(self, result: CaneDrawResult | None) -> None:
        self._result = result
        sim = result.result if result is not None else None
        self._render_outputs(result)
        self.pushScalingButton.setEnabled(bool(result is not None and result.ok))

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

    def _render_outputs(self, res: CaneDrawResult | None) -> None:
        all_cards = (
            self.kpiTmax, self.kpiVf, self.kpiSStack, self.kpiSie,
            self.kpiPcore0, self.kpiOdc, self.kpiIdc, self.kpiDcoreC,
            *self.kpiSce, *self.kpiPcap0, *self.kpiDc, *self.kpiTc,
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
        self.kpiPcore0.set_data(_fmt_num(pa_to_mbar(res.P_core_0), ".3g"))
        self.kpiOdc.set_data(_fmt_num(m_to_mm(res.OD_c), ".4g"))
        self.kpiIdc.set_data(_fmt_num(m_to_mm(res.ID_c), ".4g"))
        self.kpiDcoreC.set_data(_fmt_num(m_to_mm(res.D_core_c), ".4g"))
        for i in range(MAX_NESTED_RINGS):
            if i < len(res.S_ce_st):
                self.kpiSce[i].set_data(_fmt_num(res.S_ce_st[i], ".4f"))
            else:
                self.kpiSce[i].reset()
            if i < len(res.P_cap_0):
                self.kpiPcap0[i].set_data(
                    _fmt_num(pa_to_mbar(res.P_cap_0[i]), ".3g")
                )
            else:
                self.kpiPcap0[i].reset()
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

    # -- views --------------------------------------------------------------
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

    # -- bridge -------------------------------------------------------------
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

    # -- data exchange & persistence ---------------------------------------
    @property
    def nb_nested(self) -> int:
        return int(self.nestedSpinBox.value())

    @property
    def core_bc(self) -> ChannelTopBC:
        data = self.coreBcCombo.currentData()
        return data if isinstance(data, ChannelTopBC) else ChannelTopBC.OPEN

    @property
    def cap_bc(self) -> ChannelTopBC:
        data = self.capBcCombo.currentData()
        return data if isinstance(data, ChannelTopBC) else ChannelTopBC.OPEN

    def set_channel_bcs(
        self,
        core_bc: ChannelTopBC | None = None,
        cap_bc: ChannelTopBC | None = None,
    ) -> None:
        """Select core and/or capillary top-end boundary conditions."""
        for combo, target in (
            (self.coreBcCombo, core_bc),
            (self.capBcCombo, cap_bc),
        ):
            if target is None:
                continue
            for idx in range(combo.count()):
                if combo.itemData(idx) == target:
                    combo.setCurrentIndex(idx)
                    break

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
            core_bc=self.core_bc,
            cap_bc=self.cap_bc,
            L_cane=read_double(self.lCaneEdit, DEFAULT_CANE_L_CANE_M),
        )

    def collect_state(self) -> dict:
        """Capture tab state for ``ui_state['cane_drawing']`` persistence."""
        return {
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
            "core_bc": self.core_bc.value,
            "cap_bc": self.cap_bc.value,
            "l_cane": self.lCaneEdit.text(),
        }

    def apply_state(self, state: dict) -> None:
        """Restore tab state captured by :meth:`collect_state`."""
        if not isinstance(state, dict):
            return
        self._restoring = True
        try:
            with contextlib.ExitStack() as ctx:
                widgets = (
                    self.ncapSpinBox, self.nestedSpinBox,
                    self.odStackEdit, self.idStackEdit,
                    *self.dstEdits, *self.tstEdits,
                    self.sStackEdit, self.tensionEdit, self.feedSpeedEdit,
                    self.tmaxMinEdit, self.tmaxMaxEdit,
                    self.coreBcCombo, self.capBcCombo, self.lCaneEdit,
                )
                for w in widgets:
                    w.blockSignals(True)
                    ctx.callback(w.blockSignals, False)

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
                    ("l_cane", self.lCaneEdit),
                ):
                    if isinstance(state.get(key), str):
                        edit.setText(state[key])
                for key, combo in (
                    ("core_bc", self.coreBcCombo),
                    ("cap_bc", self.capBcCombo),
                ):
                    raw = state.get(key)
                    if isinstance(raw, str):
                        with contextlib.suppress(ValueError):
                            bc = ChannelTopBC(raw)
                            for idx in range(combo.count()):
                                if combo.itemData(idx) == bc:
                                    combo.setCurrentIndex(idx)
                                    break
                for key, edits in (
                    ("d_st", self.dstEdits),
                    ("t_st", self.tstEdits),
                ):
                    for i, txt in enumerate(state.get(key, [])[: len(edits)]):
                        if isinstance(txt, str):
                            edits[i].setText(txt)
            self._apply_nested_gating()
            self._apply_bc_gating()
            self._update_badges()
        finally:
            self._restoring = False

    # -- helpers for tests --------------------------------------------------
    def status_text(self) -> str:
        return self.status_label.text()

    def banner_visible(self) -> bool:
        return self.warn_banner.isVisibleTo(self)

    def is_running(self) -> bool:
        return self._worker is not None and self._worker.isRunning()
