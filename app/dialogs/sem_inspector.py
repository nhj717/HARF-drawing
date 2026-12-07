"""SEM / microscope cross-section inspector dialog.

Interactive measurement front-end for
:mod:`src.sem_metrology`: shows the micrograph, overlays the
detected circles (OD, zeta envelope, ring bores / outers) and
editable capillary polygons, and offers a streamlined step-by-step
workflow:

* **1. Calibration (OD_c)** -- enter the known cane outer diameter
  and press ``Apply OD_c`` to derive the pixel size from the fitted
  ``OD_c`` circle; installing a new ``OD_c`` circle via ``Circle
  (3 pt)`` re-calibrates automatically while a valid known ``OD_c``
  is entered.
* **2. Cane circles** -- ``Auto Select All`` runs the
  annotation-aware polygon pipeline (:func:`estimate_cane_polygons`),
  ``Circle (3 pt)`` installs a circumcircle as the selected target
  (``OD_c`` / ``ID_c``), ``Pan / Zoom`` hands the canvas back to the
  navigation toolbar.
* **3. Capillary polygons** -- ``Trace Inner (ID)`` / ``Trace Outer
  (OD)`` start a boundary trace for the selected ring
  (``cap1..cap{nested}``); close via the start vertex, right-click,
  ``Enter`` or ``Finish Polygon`` (``Esc`` / ``Backspace`` undo).
  ``Edit / Add / Delete`` drags vertices, inserts vertices on edge
  clicks and deletes them again (right-click or ``Del``); the cane
  circles are locked there.  ``Ctrl+Z`` steps back through every
  canvas edit.
* **4. Export** -- every exported value is shown in the read-only
  summary and pushed to the Cane & Stack tab with a single
  ``Apply to Cane Tab``.

The nested-ring count and ``n_cap`` are inherited read-only from the
Scaling tab (``n_cap`` is only overridden when Auto Select traces
``>= 3`` ``cap1`` capillaries).  The resulting
:class:`SemApplyPayload` carries SI metres; ring bores / walls are
polygon-first (area-equivalent metrics averaged over the complete
inner+outer pairs of each ring) and fall back to the circular
estimates for rings without a polygon pair.  ``D_core_c`` is
auto-computed as ``ID_c - 2 * (d_1 + 2 * t_1)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QFont, QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QVBoxLayout,
    QWidget,
)

from app.theme import (
    AMBER,
    CYAN,
    GREEN,
    PINK,
    RED,
    TEXT_MUTED,
    mono_font_family,
    style_dark_figure,
)
from app.widgets.no_wheel import install_no_wheel_filter
from app.widgets.scroll import wrap_scroll
from app.widgets.validators import make_double_edit, read_double
from src.sem_metrology import (
    CrossSectionEstimate,
    MeasuredCircle,
    MeasuredPolygon,
    Polarity,
    ScaleCalibration,
    calibrate_from_known_od,
    estimate_cane_polygons,
    estimate_cross_section,
    fit_circle_3pt,
    normalize_sem_image,
    polygon_equivalent_metrics,
)

__all__ = ["SemApplyPayload", "SemInspectorDialog"]

_KIND_COLORS = {
    "od": CYAN,
    "zeta": GREEN,
    "core": RED,
    "ring_bore": PINK,
    "ring_outer": AMBER,
}

# Circle target selector label -> MeasuredCircle.kind.
_CIRCLE_TARGETS: tuple[tuple[str, str], ...] = (
    ("OD_c", "od"),
    ("ID_c", "zeta"),
)

_MODE_HINTS = {
    "pan": "Pan / Zoom: drag to pan, wheel or toolbar to zoom.",
    "circle": "Circle (3 pt): click 3 points on the selected rim.",
    "drag": "Edit / Add / Delete: drag a vertex; click an edge to "
    "insert one; right-click or Del a vertex to delete it.",
    "polygon": "Trace: click boundary vertices; click near the start "
    "vertex, right-click, Enter or Finish Polygon to close "
    "(Esc / Backspace undo).",
}

# Vertex grab radius (screen px) and edge-insert radius (screen px).
_VERTEX_GRAB_PX = 10.0
_EDGE_GRAB_PX = 8.0

# Maximum Ctrl+Z undo steps kept per dialog.
_UNDO_STACK_CAP = 50


@dataclass(frozen=True)
class SemApplyPayload:
    """Measurements to push into the Scaling tab (SI metres).

    ``stage`` is ``"cane"`` or ``"fiber"``; every other field is
    ``None`` / empty when it could not be measured.
    """

    stage: str
    od: float | None = None
    d_core: float | None = None
    n_cap: int | None = None
    ring_bore: tuple[float, ...] = ()
    ring_wall: tuple[float, ...] = ()
    nested: int = 0


def _point_in_polygon(x: float, y: float, v: np.ndarray) -> bool:
    """Ray-casting point-in-polygon test on ``(N, 2)`` vertices."""
    n = v.shape[0]
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = float(v[i, 0]), float(v[i, 1])
        xj, yj = float(v[j, 0]), float(v[j, 1])
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


class SemInspectorDialog(QDialog):
    """Interactive SEM / microscope cross-section inspector."""

    def __init__(
        self,
        image: np.ndarray | None = None,
        calibration: ScaleCalibration | None = None,
        stage: str = "cane",
        *,
        rgb: np.ndarray | None = None,
        nested: int = 1,
        n_cap: int | None = None,
        known_od_mm: float | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        # Idempotent app-level no-wheel guard (also covers the dialog's
        # QDoubleSpinBox / QComboBox widgets).
        install_no_wheel_filter()
        self.setWindowTitle(f"SEM / Microscope Inspector ({stage})")
        self.resize(1360, 860)
        self._image = None if image is None else np.asarray(image, float)
        # Optional RGB source (H, W, 3) for the annotation-aware Auto
        # Select polygon pipeline (estimate_cane_polygons).
        self._rgb = None if rgb is None else np.asarray(rgb, float)
        self._calibration = calibration or ScaleCalibration(None)
        self._stage = "fiber" if stage == "fiber" else "cane"
        self._pixel_size_m = self._calibration.pixel_size_m
        # Ring count inherited read-only from the Cane & Stack tab.
        self._nested = int(min(3, max(1, int(nested))))
        # Capillary count inherited from the Cane & Stack tab; only a
        # >= 3-pair Auto Select trace overrides it (see payload()).
        self._n_cap = None if n_cap is None else int(n_cap)
        # Known OD_c prefill (mm); invalid values fall back to 3.8.
        od_default = 3.8
        try:
            od_request = float(known_od_mm)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            od_request = od_default
        if not math.isfinite(od_request) or od_request <= 0.0:
            od_request = od_default
        self._od_default_mm = od_request
        self._estimate: CrossSectionEstimate | None = None
        self._norm: np.ndarray | None = None
        self._norm_y0 = 0
        self._overrides: dict[
            tuple[str, int, int], tuple[float, float, float]
        ] = {}
        # User-drawn circles (e.g. an ID_c circle on an estimate that
        # detected none) kept separate from the estimate's circles.
        self._added_circles: list[MeasuredCircle] = []
        # Editable capillary polygons (cap_inner / cap_outer, ring 1-3).
        self._polygons: list[MeasuredPolygon] = []
        self._poly_clicks: list[tuple[float, float]] = []
        self._selected_poly: int | None = None
        self._selected_vertex: int | None = None
        self._last_click: tuple[float, float] | None = None
        self._clicks: list[tuple[float, float]] = []
        self._drag_poly: int | None = None
        self._drag_vertex: int | None = None
        # Pre-drag snapshot + original vertex for the undo-on-release
        # (pushed only when the vertex actually moved).
        self._drag_undo: dict[str, object] | None = None
        self._drag_start: tuple[float, float] | None = None
        # Bounded Ctrl+Z history for every canvas mutation.
        self._undo_stack: list[dict[str, object]] = []
        self._mode = "pan"
        # Boundary traced by the Trace Inner / Trace Outer buttons.
        self._draw_boundary = "cap_inner"
        # Zoom / pan is preserved across renders once content is shown;
        # only the initial layout or Reset View re-frame the canvas.
        self._view_initialized = False
        self._cleaned_up = False
        self._mpl_cids: list[int] = []
        self._build_ui()
        if self._image is not None:
            self._detect()

    # -- UI construction ------------------------------------------------------
    def _build_ui(self) -> None:
        # Figure first: style_dark_figure also fixes Matplotlib fonts.
        self.figure = Figure(figsize=(9.0, 8.4))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self._ax = self.figure.add_subplot(111)
        self.figure.subplots_adjust(0.01, 0.01, 0.99, 0.99)
        self.navToolbar = NavigationToolbar2QT(self.canvas, self)
        style_dark_figure(self.figure, [self._ax])
        self.resetViewButton = QPushButton("Reset View")
        self.resetViewButton.setToolTip(
            "Restore the full-image view (zoom is otherwise preserved)"
        )

        # Canvas tools (exclusive): pan, 3-point circles, polygon edit
        # and the two boundary trace starters.
        self.toolPan = QPushButton("Pan / Zoom")
        self.toolCircle = QPushButton("Circle (3 pt)")
        self.toolDrag = QPushButton("Edit / Add / Delete")
        self.traceInnerButton = QPushButton("Trace Inner (ID)")
        self.traceOuterButton = QPushButton("Trace Outer (OD)")
        self.circleTargetCombo = QComboBox()
        self.circleTargetCombo.addItems(
            tuple(label for label, _kind in _CIRCLE_TARGETS)
        )
        self.circleTargetCombo.setToolTip(
            "Circular target installed by Circle (3 pt); the cane "
            "circles are locked against Edit / Add / Delete drags"
        )
        self._tool_group = QButtonGroup(self)
        for btn, tid in (
            (self.toolPan, 0),
            (self.toolCircle, 1),
            (self.toolDrag, 2),
            (self.traceInnerButton, 3),
            (self.traceOuterButton, 4),
        ):
            btn.setCheckable(True)
            self._tool_group.addButton(btn, tid)
        self.toolPan.setChecked(True)
        self._tool_group.idClicked.connect(self._on_tool)

        # Detection controls (drive Re-detect / Auto Select All).
        self.polarityCombo = QComboBox()
        self.polarityCombo.addItems(("Bright silica", "Dark boundaries"))
        self.plowSpin = QDoubleSpinBox()
        self.plowSpin.setRange(0.0, 49.0)
        self.plowSpin.setValue(0.5)
        self.plowSpin.setDecimals(1)
        self.plowSpin.setSuffix(" %")
        self.plowSpin.setLocale(QLocale.c())
        self.phighSpin = QDoubleSpinBox()
        self.phighSpin.setRange(50.5, 100.0)
        self.phighSpin.setValue(99.5)
        self.phighSpin.setDecimals(1)
        self.phighSpin.setSuffix(" %")
        self.phighSpin.setLocale(QLocale.c())
        self.redetectButton = QPushButton("Re-detect")
        self.autoSelectButton = QPushButton("Auto Select All")
        self.autoSelectButton.setToolTip(
            "Run the annotation-aware polygon pipeline "
            "(estimate_cane_polygons) and populate OD_c / ID_c "
            "circles plus editable cap1..3 inner/outer polygons"
        )

        # 1. Calibration (OD_c).
        self.knownOdEdit = make_double_edit(
            self._od_default_mm, 0.0, 1e3,
            tooltip="Known cane outer diameter OD_c (mm)",
        )
        self.knownOdApplyButton = QPushButton("Apply OD_c")
        self.knownOdApplyButton.setToolTip(
            "Derive the pixel size from the known physical OD_c and "
            "the detected outer-diameter circle"
        )
        self.pixelSizeLabel = QLabel("not calibrated")
        self.pixelSizeLabel.setWordWrap(True)
        cal_box = QGroupBox("1. Calibration (OD_c)")
        cal_grid = QGridLayout(cal_box)
        cal_grid.addWidget(QLabel("Known OD_c (mm)"), 0, 0)
        cal_grid.addWidget(self.knownOdEdit, 0, 1)
        cal_grid.addWidget(self.knownOdApplyButton, 1, 0, 1, 2)
        cal_grid.addWidget(self.pixelSizeLabel, 2, 0, 1, 2)
        cal_grid.setColumnStretch(1, 1)

        # 2. Cane circles & auto select.
        circles_box = QGroupBox("2. Cane Circles & Auto Select")
        circles_grid = QGridLayout(circles_box)
        circles_grid.addWidget(self.autoSelectButton, 0, 0)
        circles_grid.addWidget(self.redetectButton, 0, 1)
        circles_grid.addWidget(QLabel("Polarity"), 1, 0)
        circles_grid.addWidget(self.polarityCombo, 1, 1)
        circles_grid.addWidget(QLabel("p_low"), 2, 0)
        circles_grid.addWidget(self.plowSpin, 2, 1)
        circles_grid.addWidget(QLabel("p_high"), 3, 0)
        circles_grid.addWidget(self.phighSpin, 3, 1)
        circles_grid.addWidget(self.toolCircle, 4, 0)
        circles_grid.addWidget(self.circleTargetCombo, 4, 1)
        circles_grid.addWidget(self.toolPan, 5, 0, 1, 2)
        circles_grid.setColumnStretch(1, 1)

        # 3. Capillary polygons (nested count inherited read-only).
        self.nestedLabel = QLabel(
            f"Nested rings: {self._nested} (from Cane & Stack)"
        )
        self.nestedLabel.setWordWrap(True)
        self.polyRingCombo = QComboBox()
        self.polyRingCombo.addItems(
            tuple(f"cap{i + 1}" for i in range(self._nested))
        )
        self.finishPolyButton = QPushButton("Finish Polygon")
        self.deletePolyButton = QPushButton("Delete Cap")
        self.clearRingButton = QPushButton("Clear Ring")
        poly_box = QGroupBox("3. Capillary Polygons")
        poly_grid = QGridLayout(poly_box)
        poly_grid.addWidget(self.nestedLabel, 0, 0, 1, 2)
        poly_grid.addWidget(QLabel("Ring"), 1, 0)
        poly_grid.addWidget(self.polyRingCombo, 1, 1)
        poly_grid.addWidget(self.traceInnerButton, 2, 0)
        poly_grid.addWidget(self.traceOuterButton, 2, 1)
        poly_grid.addWidget(self.finishPolyButton, 3, 0)
        poly_grid.addWidget(self.toolDrag, 3, 1)
        poly_grid.addWidget(self.deletePolyButton, 4, 0)
        poly_grid.addWidget(self.clearRingButton, 4, 1)
        poly_grid.setColumnStretch(1, 1)

        # Estimate readout.
        self.infoLabel = QLabel("No analysis yet.")
        self.infoLabel.setWordWrap(True)
        self.infoLabel.setFont(QFont(mono_font_family(), 9))
        info_box = QGroupBox("Estimate")
        info_layout = QVBoxLayout(info_box)
        info_layout.addWidget(self.infoLabel)

        # 4. Export summary + single apply.
        unit = "mm" if self._stage == "cane" else "µm"
        self.exportSummaryLabel = QLabel("Not calibrated yet.")
        self.exportSummaryLabel.setWordWrap(True)
        self.exportSummaryLabel.setFont(QFont(mono_font_family(), 9))
        self.applyButton = QPushButton(
            f"Apply to {'Cane' if self._stage == 'cane' else 'Fiber'} Tab"
        )
        self.applyButton.setToolTip(
            "Export every value below to the Cane & Stack tab"
        )
        self.applyButton.setDefault(True)
        export_box = QGroupBox(f"4. Values to Export to Cane & Stack [{unit}]")
        export_layout = QVBoxLayout(export_box)
        export_layout.addWidget(self.exportSummaryLabel)
        export_layout.addWidget(self.applyButton)

        self.statusLabel = QLabel("Ready.")
        self.statusLabel.setWordWrap(True)

        self.buttonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Cancel
        )

        # Layout: compact scrolling sidebar + maximized canvas.
        left = QWidget()
        left.setMinimumWidth(300)
        left.setMaximumWidth(352)
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(cal_box)
        left_layout.addWidget(circles_box)
        left_layout.addWidget(poly_box)
        left_layout.addWidget(info_box)
        left_layout.addWidget(export_box)
        left_layout.addWidget(self.statusLabel)
        left_layout.addStretch(1)

        top_row = QHBoxLayout()
        top_row.addWidget(self.navToolbar, 1)
        top_row.addWidget(self.resetViewButton)
        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addLayout(top_row)
        right_layout.addWidget(self.canvas, stretch=1)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(wrap_scroll(left))
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes((352, 1000))
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)
        layout.addWidget(self.buttonBox)

        # Signal wiring.
        self.resetViewButton.clicked.connect(self._reset_view)
        self.redetectButton.clicked.connect(self._detect)
        self.autoSelectButton.clicked.connect(self._auto_select)
        self.knownOdApplyButton.clicked.connect(self._apply_known_od)
        self.finishPolyButton.clicked.connect(self._finish_polygon)
        self.deletePolyButton.clicked.connect(self._delete_polygon)
        self.clearRingButton.clicked.connect(self._clear_ring)
        self.applyButton.clicked.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        self._mpl_cids = [
            self.canvas.mpl_connect("button_press_event", self._on_press),
            self.canvas.mpl_connect("motion_notify_event", self._on_motion),
            self.canvas.mpl_connect("button_release_event", self._on_release),
        ]
        self._undo_shortcut = QShortcut(
            QKeySequence.StandardKey.Undo, self
        )
        self._undo_shortcut.activated.connect(self._on_undo)

    def cleanup(self) -> None:
        """Disconnect Matplotlib callbacks and close the figure/canvas."""
        if self._cleaned_up:
            return
        self._cleaned_up = True
        for cid in self._mpl_cids:
            self.canvas.mpl_disconnect(cid)
        self._mpl_cids.clear()
        self.figure.clear()
        plt.close(self.figure)
        self.canvas.close()

    def done(self, result: int) -> None:  # (Qt override)
        self.cleanup()
        super().done(result)

    def closeEvent(self, event) -> None:  # (Qt override)
        self.cleanup()
        super().closeEvent(event)

    # -- analysis ------------------------------------------------------------
    def _polarity(self) -> Polarity:
        if self.polarityCombo.currentText().startswith("Dark"):
            return Polarity.DARK_BOUNDARIES
        return Polarity.BRIGHT_SILICA

    def _detect(self) -> None:
        if self._image is None:
            return
        polarity = self._polarity()
        try:
            est = estimate_cross_section(
                self._image,
                polarity,
                self._pixel_size_m,
                n_cap_hint=self._n_cap,
                nested_hint=self._nested,
                p_low=self.plowSpin.value(),
                p_high=self.phighSpin.value(),
            )
        except ValueError as exc:
            self._set_status(f"Detection failed: {exc}")
            return
        banner = est.banner_crop_rows
        if banner is not None and banner[0] == 0:
            content = self._image[banner[1] :]
            self._norm_y0 = int(banner[1])
        elif banner is not None:
            content = self._image[: banner[0]]
            self._norm_y0 = 0
        else:
            content = self._image
            self._norm_y0 = 0
        self._norm = normalize_sem_image(
            content,
            polarity,
            self.plowSpin.value(),
            self.phighSpin.value(),
        )
        self.set_analysis(est, self._calibration)

    def _auto_select(self) -> None:
        """Populate circles + editable polygons via Auto Select."""
        src = self._rgb if self._rgb is not None else self._image
        if src is None:
            self._set_status("Auto Select needs a loaded image.")
            return
        try:
            est = estimate_cane_polygons(src)
        except ValueError as exc:
            self._set_status(f"Auto Select failed: {exc}")
            return
        self._push_undo()
        self.set_analysis(est, self._calibration)
        self._set_status(
            f"Auto Select: {len(est.capillary_pairs)} capillary "
            "polygon pair(s); drag vertices to adjust."
        )

    def set_analysis(
        self,
        estimate: CrossSectionEstimate,
        calibration: ScaleCalibration | None = None,
    ) -> None:
        """Install an estimate (and optional calibration) and redraw."""
        self._estimate = estimate
        self._overrides.clear()
        self._added_circles.clear()
        self._polygons = list(estimate.polygons)
        self._poly_clicks.clear()
        self._selected_poly = None
        self._selected_vertex = None
        if calibration is not None:
            self._calibration = calibration
            if calibration.pixel_size_m:
                self._pixel_size_m = calibration.pixel_size_m
        self._update_info()
        self._render()
        self._set_status("Analysis installed.")

    # -- calibration -----------------------------------------------------------
    def _apply_known_od(self) -> None:
        """Derive the pixel size from the known physical cane OD."""
        od_px: float | None = None
        circle = next(
            (c for c in self._effective_circles() if c.kind == "od"),
            None,
        )
        if circle is not None:
            od_px = 2.0 * circle.r
        elif self._estimate is not None:
            od_px = self._estimate.od_px
        if od_px is None or not math.isfinite(od_px) or od_px <= 0.0:
            self._set_status(
                "Known OD_c needs a detected outer diameter first."
            )
            return
        try:
            cal = calibrate_from_known_od(od_px, read_double(self.knownOdEdit))
        except ValueError as exc:
            self._set_status(f"Known OD_c error: {exc}")
            return
        self._push_undo()
        self._pixel_size_m = cal.pixel_size_m
        self._calibration = cal
        self._update_info()
        self._set_status(f"Calibrated: {cal.pixel_size_m * 1e6:.4f} µm/px.")

    def _maybe_recalibrate_od(self) -> None:
        """Re-derive the pixel size after an OD_c circle edit."""
        od_mm = read_double(self.knownOdEdit)
        if not math.isfinite(od_mm) or od_mm <= 0.0:
            return
        self._apply_known_od()

    # -- canvas interaction --------------------------------------------------
    def _on_tool(self, tool_id: int) -> None:
        modes = {
            0: "pan",
            1: "circle",
            2: "drag",
            3: "polygon",
            4: "polygon",
        }
        self._mode = modes.get(tool_id, "pan")
        if tool_id == 3:
            self._draw_boundary = "cap_inner"
        elif tool_id == 4:
            self._draw_boundary = "cap_outer"
        self._clicks.clear()
        self._poly_clicks.clear()
        self._drag_poly = None
        self._drag_vertex = None
        self._drag_undo = None
        self._drag_start = None
        self._selected_vertex = None
        if self._mode == "pan":
            self.navToolbar.pan()
        elif self.navToolbar.mode:
            if self.navToolbar.mode.startswith("pan"):
                self.navToolbar.pan()
            elif self.navToolbar.mode.startswith("zoom"):
                self.navToolbar.zoom()
        self._set_status(_MODE_HINTS.get(self._mode, ""))

    def keyPressEvent(self, event) -> None:
        """Keyboard: Ctrl+Z undoes, Esc/Backspace undo or exit a
        trace, Enter closes, Delete removes the selected vertex."""
        key = event.key()
        mods = getattr(
            event, "modifiers", lambda: Qt.KeyboardModifier.NoModifier
        )()
        if key == Qt.Key.Key_Z and mods & Qt.KeyboardModifier.ControlModifier:
            self._on_undo()
            event.accept()
            return
        if self._mode == "polygon" and key in (
            Qt.Key.Key_Escape,
            Qt.Key.Key_Backspace,
        ):
            if self._poly_clicks:
                self._poly_clicks.pop()
                self._render()
                event.accept()
                return
            if key == Qt.Key.Key_Escape:
                self.toolPan.setChecked(True)
                self._on_tool(0)
                event.accept()
                return
        if self._mode == "polygon" and key in (
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
        ):
            self._finish_polygon()
            event.accept()
            return
        if self._mode == "drag" and key in (
            Qt.Key.Key_Delete,
            Qt.Key.Key_Backspace,
        ):
            if self._remove_vertex(
                self._selected_poly, self._selected_vertex
            ):
                event.accept()
                return
        super().keyPressEvent(event)

    # -- undo ------------------------------------------------------------------
    def _snapshot_state(self) -> dict[str, object]:
        """Deep-enough copy of every canvas state the undo restores."""
        return {
            "polygons": [
                replace(p, vertices=np.array(p.vertices, copy=True))
                for p in self._polygons
            ],
            "overrides": dict(self._overrides),
            "added_circles": list(self._added_circles),
            "clicks": list(self._clicks),
            "poly_clicks": list(self._poly_clicks),
            "selected_poly": self._selected_poly,
            "selected_vertex": self._selected_vertex,
            "pixel_size_m": self._pixel_size_m,
            "calibration": self._calibration,
            "estimate": self._estimate,
            "mode": self._mode,
            "draw_boundary": self._draw_boundary,
        }

    def _push_undo(self, snapshot: dict[str, object] | None = None) -> None:
        """Append a snapshot (pre-mutation by default) to the undo stack."""
        self._undo_stack.append(
            snapshot if snapshot is not None else self._snapshot_state()
        )
        if len(self._undo_stack) > _UNDO_STACK_CAP:
            del self._undo_stack[: len(self._undo_stack) - _UNDO_STACK_CAP]

    def _restore_snapshot(self, snap: dict[str, object]) -> None:
        """Reinstall a snapshot, keeping the current zoom / pan."""
        self._polygons = [
            replace(p, vertices=np.array(p.vertices, copy=True))
            for p in snap["polygons"]
        ]
        self._overrides = dict(snap["overrides"])
        self._added_circles = list(snap["added_circles"])
        self._clicks = list(snap["clicks"])
        self._poly_clicks = list(snap["poly_clicks"])
        self._selected_poly = snap["selected_poly"]
        self._selected_vertex = snap["selected_vertex"]
        self._pixel_size_m = snap["pixel_size_m"]
        self._calibration = snap["calibration"]
        self._estimate = snap["estimate"]
        self._mode = snap["mode"]
        self._draw_boundary = snap["draw_boundary"]
        tool_ids = {"pan": 0, "circle": 1, "drag": 2, "polygon": 3}
        btn = self._tool_group.button(tool_ids.get(self._mode, 0))
        if btn is not None:
            btn.setChecked(True)
        if self._mode != "pan" and self.navToolbar.mode:
            toolbar_mode = self.navToolbar.mode
            if toolbar_mode.startswith("pan"):
                self.navToolbar.pan()
            elif toolbar_mode.startswith("zoom"):
                self.navToolbar.zoom()
        self._update_info()
        self._render()

    def undo(self) -> None:
        """Step the canvas back to the previous undo snapshot."""
        if not self._undo_stack:
            self._set_status("Nothing to undo.")
            return
        self._restore_snapshot(self._undo_stack.pop())
        self._set_status(
            f"Undo: {len(self._undo_stack)} step(s) remaining."
        )

    def _on_undo(self) -> None:
        """Ctrl+Z: undo line edits first, then the canvas state."""
        focus = self.focusWidget()
        if isinstance(focus, QLineEdit) and focus.isUndoAvailable():
            focus.undo()
            return
        self.undo()

    def _on_press(self, event) -> None:
        if event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        self._last_click = (x, y)
        button = getattr(event, "button", 1)
        if self._mode == "polygon" and button == 3:
            # Right-click closes the in-progress polygon.
            self._finish_polygon()
            self._render()
            return
        if button != 1:
            if self._mode == "drag" and button == 3:
                self._right_click_delete_vertex(x, y)
            return
        if self._mode == "circle":
            self._push_undo()
            self._clicks.append((x, y))
            if len(self._clicks) >= 3:
                self._finish_circle(x, y)
            self._render()
        elif self._mode == "polygon":
            # A double-click re-presses near the last vertex; it only
            # appends, never closes (closing is an explicit action).
            near_start = (
                len(self._poly_clicks) >= 3
                and not getattr(event, "dblclick", False)
                and self._screen_dist(x, y, *self._poly_clicks[0])
                <= _VERTEX_GRAB_PX
            )
            if near_start:
                self._finish_polygon()
            else:
                self._push_undo()
                self._poly_clicks.append((x, y))
            self._render()
        elif self._mode == "drag":
            vertex = self._nearest_polygon_vertex(x, y)
            if vertex is not None:
                self._drag_poly, self._drag_vertex = vertex
                self._selected_poly, self._selected_vertex = vertex
                # Snapshot the pre-drag state; it is only pushed to
                # the undo stack on release if the vertex moved.
                self._drag_undo = self._snapshot_state()
                verts = self._polygons[vertex[0]].vertices
                self._drag_start = (
                    float(verts[vertex[1], 0]),
                    float(verts[vertex[1], 1]),
                )
                self._render()
                return
            edge = self._nearest_polygon_edge(x, y)
            if edge is not None:
                self._insert_vertex(*edge)
                return
            inside = self._polygon_at(x, y)
            if inside is not None:
                self._selected_poly = inside
                self._selected_vertex = None
                self._render()
                return
            # Cane circles (OD_c / ID_c) are locked in Edit mode: only
            # Circle (3 pt) and Auto Select can set or re-fit them.

    def _on_motion(self, event) -> None:
        if event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        if (
            self._mode == "drag"
            and self._drag_poly is not None
            and self._drag_vertex is not None
        ):
            verts = self._polygons[self._drag_poly].vertices
            verts[self._drag_vertex, 0] = x
            verts[self._drag_vertex, 1] = y
            self._render()

    def _on_release(self, event) -> None:
        if event.button != 1:
            return
        if self._drag_poly is not None:
            moved = False
            if (
                self._drag_undo is not None
                and self._drag_start is not None
                and self._drag_vertex is not None
                and self._drag_poly < len(self._polygons)
                and self._drag_vertex
                < self._polygons[self._drag_poly].vertices.shape[0]
            ):
                v = self._polygons[self._drag_poly].vertices[
                    self._drag_vertex
                ]
                moved = (
                    float(v[0]) != self._drag_start[0]
                    or float(v[1]) != self._drag_start[1]
                )
            if moved:
                self._push_undo(self._drag_undo)
            self._update_info()
        self._drag_undo = None
        self._drag_start = None
        self._drag_poly = None
        self._drag_vertex = None

    def _finish_circle(self, x: float, y: float) -> None:
        # Snapshot BEFORE clearing the 3-point clicks so undo
        # restores the pre-finish circle state.
        snap = self._snapshot_state()
        p0, p1, p2 = self._clicks[0], self._clicks[1], self._clicks[2]
        self._clicks.clear()
        label = self.circleTargetCombo.currentText()
        kind = dict(_CIRCLE_TARGETS).get(label, "od")
        try:
            xc, yc, r = fit_circle_3pt(p0, p1, p2)
        except ValueError as exc:
            self._set_status(f"Circle error: {exc}")
            return
        existing = next(
            (c for c in self._effective_circles() if c.kind == kind), None
        )
        self._push_undo(snap)
        if existing is not None:
            self._overrides[(kind, existing.ring, existing.azimuth)] = (
                xc,
                yc,
                r,
            )
        else:
            self._added_circles = [
                c for c in self._added_circles if c.kind != kind
            ]
            self._added_circles.append(
                MeasuredCircle(kind, 0, 0, xc, yc, r)
            )
        self._update_info()
        self._set_status(f"Installed {label} circle (r = {r:.1f} px).")
        if kind == "od":
            self._maybe_recalibrate_od()

    # -- screen-pixel hit testing ---------------------------------------------
    def _px_per_data(self) -> float:
        """Screen pixels per data unit along x (robust fallback 1)."""
        try:
            p0 = self._ax.transData.transform((0.0, 0.0))
            p1 = self._ax.transData.transform((1.0, 0.0))
            scale = abs(float(p1[0]) - float(p0[0]))
            if math.isfinite(scale) and scale > 1e-9:
                return scale
        except Exception:  # pragma: no cover - transform pre-layout
            pass
        return 1.0

    def _grab_data(self, screen_px: float) -> float:
        """A screen-pixel grab radius converted to data units."""
        return screen_px / self._px_per_data()

    def _screen_dist(
        self, x0: float, y0: float, x1: float, y1: float
    ) -> float:
        """Distance between two data points measured in screen px."""
        return math.hypot(x1 - x0, y1 - y0) * self._px_per_data()

    # -- polygons ---------------------------------------------------------------
    def _poly_centroid(self, poly: MeasuredPolygon) -> tuple[float, float]:
        v = poly.vertices
        return float(v[:, 0].mean()), float(v[:, 1].mean())

    def _ring_pairs(
        self, ring: int
    ) -> list[tuple[MeasuredPolygon, MeasuredPolygon]]:
        """Inner + outer polygons of one ring, paired by proximity."""
        inners = [
            p
            for p in self._polygons
            if p.ring == ring and p.kind == "cap_inner"
        ]
        outers = [
            p
            for p in self._polygons
            if p.ring == ring and p.kind == "cap_outer"
        ]
        pairs: list[tuple[MeasuredPolygon, MeasuredPolygon]] = []
        used: set[int] = set()
        for inner in inners:
            ci = self._poly_centroid(inner)
            best = None
            best_d = 1e18
            for j, outer in enumerate(outers):
                if j in used:
                    continue
                co = self._poly_centroid(outer)
                d = math.hypot(ci[0] - co[0], ci[1] - co[1])
                if d < best_d:
                    best_d = d
                    best = j
            if best is not None:
                used.add(best)
                pairs.append((inner, outers[best]))
        return pairs

    def _ring_polygon_metrics(
        self, ring: int
    ) -> tuple[float | None, float | None]:
        """Ring-mean (d_eq, t_eq) in pixels over complete pairs."""
        pairs = self._ring_pairs(ring)
        if not pairs:
            return None, None
        d_list: list[float] = []
        t_list: list[float] = []
        for inner, outer in pairs:
            _a_in, _a_out, d_eq, _delta_eq, t_eq = (
                polygon_equivalent_metrics(inner.vertices, outer.vertices)
            )
            d_list.append(d_eq)
            t_list.append(t_eq)
        return float(np.mean(d_list)), float(np.mean(t_list))

    def _nearest_polygon_vertex(
        self, x: float, y: float
    ) -> tuple[int, int] | None:
        best: tuple[int, int] | None = None
        best_d = self._grab_data(_VERTEX_GRAB_PX)
        for pi, poly in enumerate(self._polygons):
            v = poly.vertices
            if v.shape[0] == 0:
                continue
            d = np.hypot(v[:, 0] - x, v[:, 1] - y)
            j = int(np.argmin(d))
            if float(d[j]) < best_d:
                best_d = float(d[j])
                best = (pi, j)
        return best

    def _nearest_polygon_edge(
        self, x: float, y: float
    ) -> tuple[int, int, float, float] | None:
        """Closest polygon edge within the insert radius.

        Returns ``(poly_index, insert_before_vertex, px, py)`` where
        ``(px, py)`` is the projected click point on the edge.
        """
        best: tuple[int, int, float, float] | None = None
        best_d = _EDGE_GRAB_PX
        for pi, poly in enumerate(self._polygons):
            v = poly.vertices
            if v.shape[0] < 3:
                continue
            for i in range(v.shape[0]):
                j = (i + 1) % v.shape[0]
                ax_, ay_ = float(v[i, 0]), float(v[i, 1])
                bx, by = float(v[j, 0]), float(v[j, 1])
                dx, dy = bx - ax_, by - ay_
                len2 = dx * dx + dy * dy
                if len2 <= 1e-12:
                    continue
                t = ((x - ax_) * dx + (y - ay_) * dy) / len2
                t = min(1.0, max(0.0, t))
                px, py = ax_ + t * dx, ay_ + t * dy
                d = self._screen_dist(x, y, px, py)
                if d < best_d:
                    best_d = d
                    best = (pi, j, px, py)
        return best

    def _insert_vertex(
        self, pi: int, j: int, px: float, py: float
    ) -> None:
        """Insert a vertex at ``(px, py)`` before index ``j`` and drag
        it right away."""
        poly = self._polygons[pi]
        self._push_undo()
        verts = np.insert(poly.vertices, j, (px, py), axis=0)
        self._polygons[pi] = replace(poly, vertices=verts)
        self._drag_poly, self._drag_vertex = pi, j
        self._selected_poly, self._selected_vertex = pi, j
        # The insert is one undo step: the immediate drag of the new
        # vertex does not push a second snapshot.
        self._drag_undo = None
        self._drag_start = None
        self._render()
        self._set_status(
            "Vertex inserted on edge; drag to place it."
        )

    def _remove_vertex(self, pi: int | None, vi: int | None) -> bool:
        """Delete vertex ``vi`` of polygon ``pi`` (kept >= 3 verts)."""
        if pi is None or vi is None or pi >= len(self._polygons):
            return False
        poly = self._polygons[pi]
        if poly.vertices.shape[0] <= 3:
            self._set_status("Polygon needs at least 3 vertices.")
            return False
        self._push_undo()
        verts = np.delete(poly.vertices, vi, axis=0)
        self._polygons[pi] = replace(poly, vertices=verts)
        self._selected_vertex = None
        self._update_info()
        self._render()
        return True

    def _right_click_delete_vertex(self, x: float, y: float) -> None:
        vertex = self._nearest_polygon_vertex(x, y)
        if vertex is None:
            return
        self._remove_vertex(vertex[0], vertex[1])

    def _polygon_at(self, x: float, y: float) -> int | None:
        for pi, poly in enumerate(self._polygons):
            if _point_in_polygon(x, y, poly.vertices):
                return pi
        return None

    def _nearest_polygon(self, x: float, y: float) -> int | None:
        best: int | None = None
        best_d = 1e18
        for pi, poly in enumerate(self._polygons):
            cx, cy = self._poly_centroid(poly)
            d = math.hypot(cx - x, cy - y)
            if d < best_d:
                best_d = d
                best = pi
        return best

    def _finish_polygon(self) -> None:
        """Close the in-progress polygon for the selected ring/boundary."""
        # Snapshot BEFORE clearing the in-progress clicks so undo
        # restores the pre-finish trace state.
        snap = self._snapshot_state()
        clicks = self._poly_clicks
        self._poly_clicks = []
        if len(clicks) < 3:
            self._set_status("Polygon needs at least 3 vertices.")
            self._render()
            return
        ring = self.polyRingCombo.currentIndex() + 1
        kind = self._draw_boundary
        index = sum(
            1 for p in self._polygons if p.ring == ring and p.kind == kind
        )
        self._push_undo(snap)
        self._polygons.append(
            MeasuredPolygon(kind, ring, index, np.asarray(clicks, float))
        )
        self._selected_poly = len(self._polygons) - 1
        self._selected_vertex = None
        self._update_info()
        self._render()
        boundary = "Inner (ID)" if kind == "cap_inner" else "Outer (OD)"
        self._set_status(
            f"Added {boundary} polygon for "
            f"{self.polyRingCombo.currentText()} (tube {index + 1})."
        )

    def _pair_partner(self, poly: MeasuredPolygon, exclude: int) -> int | None:
        """Index of ``poly``'s inner/outer pair partner (centroid-nearest
        opposite-kind polygon of the same ring), or ``None``."""
        other_kind = "cap_outer" if poly.kind == "cap_inner" else "cap_inner"
        cx, cy = self._poly_centroid(poly)
        best: int | None = None
        best_d = 1e18
        for j, q in enumerate(self._polygons):
            if j == exclude or q.ring != poly.ring or q.kind != other_kind:
                continue
            qx, qy = self._poly_centroid(q)
            d = math.hypot(cx - qx, cy - qy)
            if d < best_d:
                best_d = d
                best = j
        return best

    def _reindex_polygons(self) -> None:
        """Renumber tube ``index`` fields per (ring, kind) after a
        mutation so later tracings and status texts stay contiguous."""
        counters: dict[tuple[int, str], int] = {}
        renumbered: list[MeasuredPolygon] = []
        for poly in self._polygons:
            key = (poly.ring, poly.kind)
            index = counters.get(key, 0)
            counters[key] = index + 1
            if index != poly.index:
                poly = replace(poly, index=index)
            renumbered.append(poly)
        self._polygons = renumbered

    def _delete_polygon(self) -> None:
        """Remove the selected (or nearest) polygon and its pair partner.

        Ring metrics are computed from complete inner+outer pairs
        (``_ring_pairs``), so a lone half-pair is dead state: deleting
        one member of a tube removes the whole measurement pair.
        """
        idx = self._selected_poly
        if idx is None:
            ref = self._last_click or (0.0, 0.0)
            idx = self._nearest_polygon(ref[0], ref[1])
        if idx is None or idx >= len(self._polygons):
            self._set_status("No polygon to delete.")
            return
        removed = self._polygons[idx]
        partner = self._pair_partner(removed, exclude=idx)
        self._push_undo()
        if partner is not None:
            self._polygons.pop(partner)
            if partner < idx:
                idx -= 1
            self._polygons.pop(idx)
        else:
            self._polygons.pop(idx)
        self._selected_poly = None
        self._selected_vertex = None
        self._reindex_polygons()
        self._update_info()
        self._render()
        if partner is not None:
            self._set_status(
                f"Deleted {removed.kind} + pair partner of "
                f"ring {removed.ring}."
            )
        else:
            self._set_status(
                f"Deleted polygon {removed.kind} of ring {removed.ring}."
            )

    def _clear_ring(self) -> None:
        """Remove every polygon of the active ring."""
        ring = self.polyRingCombo.currentIndex() + 1
        before = len(self._polygons)
        self._push_undo()
        self._polygons = [p for p in self._polygons if p.ring != ring]
        self._selected_poly = None
        self._selected_vertex = None
        self._reindex_polygons()
        self._update_info()
        self._render()
        self._set_status(
            f"Cleared {before - len(self._polygons)} polygon(s) "
            f"from ring {ring}."
        )

    # -- rendering -----------------------------------------------------------
    def _effective_circles(self) -> list[MeasuredCircle]:
        est = self._estimate
        base = list(est.circles) if est is not None else []
        out: list[MeasuredCircle] = []
        for c in [*base, *self._added_circles]:
            ov = self._overrides.get((c.kind, c.ring, c.azimuth))
            if ov is None:
                out.append(c)
            else:
                out.append(MeasuredCircle(c.kind, c.ring, c.azimuth, *ov))
        return out

    def _reset_limits(self) -> None:
        """Frame the image (or, without one, every circle / polygon)."""
        if self._image is not None:
            h, w = self._image.shape[:2]
            self._ax.set_xlim(-0.5, w - 0.5)
            self._ax.set_ylim(h - 0.5, -0.5)  # raster
            return
        circles = self._effective_circles()
        if not circles and not self._polygons:
            return
        xs = [c.xc - c.r for c in circles]
        xe = [c.xc + c.r for c in circles]
        ys = [c.yc - c.r for c in circles]
        ye = [c.yc + c.r for c in circles]
        for v in (p.vertices for p in self._polygons):
            xs.append(float(v[:, 0].min()))
            xe.append(float(v[:, 0].max()))
            ys.append(float(v[:, 1].min()))
            ye.append(float(v[:, 1].max()))
        pad = 10.0
        self._ax.set_xlim(min(xs) - pad, max(xe) + pad)
        self._ax.set_ylim(max(ye) + pad, min(ys) - pad)  # raster

    def _reset_view(self) -> None:
        """Restore the full-image view (Reset View button)."""
        self._view_initialized = False
        self._render()

    def _render(self) -> None:
        prev_xlim = None
        prev_ylim = None
        if self._view_initialized:
            prev_xlim = self._ax.get_xlim()
            prev_ylim = self._ax.get_ylim()
        self._ax.clear()
        if self._image is not None:
            self._ax.imshow(
                self._image,
                cmap="gray",
                origin="upper",
                interpolation="nearest",
            )
        circles = self._effective_circles()
        if self._image is None and not circles and not self._polygons:
            self._ax.text(
                0.5, 0.5, "no image loaded", ha="center", va="center",
                color=TEXT_MUTED, transform=self._ax.transAxes,
            )
        for c in circles:
            self._ax.add_patch(
                Circle(
                    (c.xc, c.yc), c.r, fill=False,
                    color=_KIND_COLORS.get(c.kind, TEXT_MUTED), lw=1.1,
                )
            )
        for pi, poly in enumerate(self._polygons):
            v = np.asarray(poly.vertices, dtype=float)
            if v.shape[0] < 2:
                continue
            closed = np.vstack([v, v[:1]])
            color = PINK if poly.kind == "cap_inner" else AMBER
            lw = 1.8 if pi == self._selected_poly else 1.1
            self._ax.plot(
                closed[:, 0], closed[:, 1], "-", color=color, lw=lw
            )
            self._ax.plot(v[:, 0], v[:, 1], "o", color=color, ms=3.5)
            if (
                pi == self._selected_poly
                and self._selected_vertex is not None
                and 0 <= self._selected_vertex < v.shape[0]
            ):
                sv = v[self._selected_vertex]
                self._ax.plot(
                    [sv[0]], [sv[1]], "o", color=CYAN, ms=6.5, mew=1.2
                )
        if self._poly_clicks:
            xs = [p[0] for p in self._poly_clicks]
            ys = [p[1] for p in self._poly_clicks]
            self._ax.plot(xs, ys, "-", color=RED, lw=1.2)
            self._ax.plot(xs, ys, "x", color=RED, ms=8)
        if self._estimate is not None:
            cx, cy = self._estimate.center_px
            self._ax.plot([cx], [cy], "+", color=RED, ms=12)
        if self._clicks:
            self._ax.plot(
                [p[0] for p in self._clicks],
                [p[1] for p in self._clicks],
                "x",
                color=RED,
                ms=9,
            )
        self._ax.set_aspect("equal")
        style_dark_figure(self.figure, [self._ax])
        if prev_xlim is not None:
            # Preserve the zoom / pan across every re-render.
            self._ax.set_xlim(*prev_xlim)
            self._ax.set_ylim(*prev_ylim)
        elif self._image is not None or circles or self._polygons:
            self._reset_limits()
            self._view_initialized = True
        self.canvas.draw_idle()

    # -- info / payload --------------------------------------------------------
    def _update_info(self) -> None:
        est = self._estimate
        pxm = self._pixel_size_m

        def length(px: float) -> str:
            return f"{px * pxm * 1e6:.2f} µm" if pxm else f"{px:.1f} px"

        lines: list[str] = []
        if (
            est is None
            and not self._polygons
            and not self._added_circles
            and pxm is None
        ):
            # Completely blank (e.g. after undoing Auto Select on a
            # dialog without image/calibration): match the initial
            # placeholder exactly.
            self.infoLabel.setText("No analysis yet.")
            self.exportSummaryLabel.setText(
                "\n".join(self._export_lines())
            )
            self.pixelSizeLabel.setText("not calibrated")
            return
        if pxm:
            lines.append(
                f"pixel size: {pxm * 1e6:.4f} µm/px "
                f"({self._calibration.method})"
            )
        else:
            lines.append("pixel size: not calibrated (known OD_c)")
        if est is None:
            lines.append("analysis : none yet")
        else:
            circles = self._effective_circles()
            od_c = next((k for k in circles if k.kind == "od"), None)
            ze = next((k for k in circles if k.kind == "zeta"), None)
            od_px = 2.0 * od_c.r if od_c is not None else est.od_px
            ze_px = 2.0 * ze.r if ze is not None else est.zeta_px
            lines.append(f"OD       : {length(od_px)}")
            lines.append(f"zeta     : {length(ze_px)}")
            lines.append(
                f"n_cap    : {est.n_cap} "
                f"(theta0 = {math.degrees(est.theta0_rad):.1f} deg)"
            )
            for i in range(len(est.ring_bore_px)):
                bore = est.ring_bore_px[i]
                wall = (
                    est.ring_wall_px[i]
                    if i < len(est.ring_wall_px) else math.nan
                )
                lines.append(
                    f"ring {i + 1}   : d={length(bore)}  "
                    f"t={length(wall)}"
                )
            for ring in (1, 2, 3):
                d_px, t_px = self._ring_polygon_metrics(ring)
                if d_px is not None and t_px is not None:
                    pairs = len(self._ring_pairs(ring))
                    lines.append(
                        f"cap{ring} poly: {pairs} pair(s)  "
                        f"d={length(d_px)}  t={length(t_px)}"
                    )
            if est.warnings:
                lines.append("warnings : " + "; ".join(est.warnings))
        self.infoLabel.setText("\n".join(lines))
        if pxm:
            self.pixelSizeLabel.setText(
                f"{pxm * 1e6:.4f} µm/px ({self._calibration.method})"
            )
        else:
            self.pixelSizeLabel.setText("not calibrated")
        self.exportSummaryLabel.setText("\n".join(self._export_lines()))

    def _ring_bore_px(self, ring: int) -> float | None:
        radii = [
            c.r
            for c in self._effective_circles()
            if c.kind == "ring_bore" and c.ring == ring
        ]
        if radii:
            return 2.0 * float(np.mean(radii))
        est = self._estimate
        if est is not None and len(est.ring_bore_px) >= ring:
            return float(est.ring_bore_px[ring - 1])
        return None

    def _ring_wall_px(self, ring: int) -> float | None:
        pairs: dict[int, dict[str, float]] = {}
        for c in self._effective_circles():
            if c.ring != ring or c.kind not in ("ring_bore", "ring_outer"):
                continue
            pairs.setdefault(c.azimuth, {})[c.kind] = c.r
        walls = [
            v["ring_outer"] - v["ring_bore"]
            for v in pairs.values()
            if "ring_outer" in v and "ring_bore" in v
        ]
        if walls:
            return float(np.mean(walls))
        est = self._estimate
        if est is not None and len(est.ring_wall_px) >= ring:
            return float(est.ring_wall_px[ring - 1])
        return None

    def _export_values(self) -> dict:
        """Every exported value in SI metres (empty before analysis)."""
        est = self._estimate
        if est is None or not self._pixel_size_m:
            return {}
        pxm = self._pixel_size_m
        circles = self._effective_circles()
        od_c = next((k for k in circles if k.kind == "od"), None)
        ze = next((k for k in circles if k.kind == "zeta"), None)
        od = (2.0 * od_c.r if od_c is not None else est.od_px) * pxm
        id_c = (2.0 * ze.r if ze is not None else est.zeta_px) * pxm
        # D_core_c = ID_c - 2 * (d_1 + 2 * t_1) from the cap1
        # effective bore + wall (polygon-first, circular fallback).
        d1_px, t1_px = self._ring_polygon_metrics(1)
        if d1_px is None:
            d1_px = self._ring_bore_px(1)
        if t1_px is None:
            t1_px = self._ring_wall_px(1)
        d_core = None
        core_invalid = False
        if id_c is not None and d1_px is not None and t1_px is not None:
            core_m = id_c - 2.0 * (d1_px + 2.0 * t1_px) * pxm
            if core_m > 0.0:
                d_core = core_m
            else:
                core_invalid = True
        # n_cap stays inherited from the Cane & Stack tab; only a
        # >= 3-pair cap1 trace overrides the detected count.
        pairs1 = len(self._ring_pairs(1))
        if pairs1 >= 3:
            n_cap: int | None = pairs1
        elif self._n_cap is not None:
            n_cap = int(self._n_cap)
        else:
            n_cap = int(est.n_cap)
        ring_bore: list[float] = []
        ring_wall: list[float] = []
        for i in range(self._nested):
            # Polygon-first per ring, circular fallback when the ring
            # has no complete inner+outer polygon pair.
            d_px, t_px = self._ring_polygon_metrics(i + 1)
            if d_px is None:
                d_px = self._ring_bore_px(i + 1)
            if t_px is None:
                t_px = self._ring_wall_px(i + 1)
            if d_px is not None and t_px is not None:
                ring_bore.append(float(d_px) * pxm)
                ring_wall.append(float(t_px) * pxm)
        return {
            "od": od,
            "id_c": id_c,
            "d_core": d_core,
            "core_invalid": core_invalid,
            "n_cap": n_cap,
            "ring_bore": ring_bore,
            "ring_wall": ring_wall,
            "nested": len(ring_bore),
        }

    def _export_lines(self) -> list[str]:
        """The read-only export summary (mm for cane, µm for fiber)."""
        vals = self._export_values()
        if not vals:
            return [
                "Not calibrated yet.",
                "Enter the known OD_c and press Apply OD_c (step 1).",
            ]
        scale = 1e3 if self._stage == "cane" else 1e6
        unit = "mm" if self._stage == "cane" else "µm"

        def fmt(m: float | None) -> str:
            return "--" if m is None else f"{m * scale:.4g} {unit}"

        lines = [
            f"OD_c     : {fmt(vals['od'])}",
            f"ID_c     : {fmt(vals['id_c'])}",
            f"D_core_c : {fmt(vals['d_core'])} (auto)",
            f"n_cap    : {vals['n_cap']}",
            f"nested   : {vals['nested']}",
        ]
        if vals["core_invalid"]:
            lines.append("D_core_c invalid (<= 0): not exported.")
        for i, (bore, wall) in enumerate(
            zip(vals["ring_bore"], vals["ring_wall"], strict=True)
        ):
            od_ci = bore + 2.0 * wall
            lines.append(
                f"cap{i + 1}    : ID_c{i + 1} = {fmt(bore)}, "
                f"t_c{i + 1} = {fmt(wall)}, OD_c{i + 1} = {fmt(od_ci)}"
            )
        return lines

    def payload(self) -> SemApplyPayload:
        """All measured values as a :class:`SemApplyPayload`."""
        vals = self._export_values()
        if not vals:
            return SemApplyPayload(stage=self._stage, nested=0)
        return SemApplyPayload(
            stage=self._stage,
            od=vals["od"],
            d_core=vals["d_core"],
            n_cap=vals["n_cap"],
            ring_bore=tuple(vals["ring_bore"]),
            ring_wall=tuple(vals["ring_wall"]),
            nested=vals["nested"],
        )

    def _set_status(self, text: str) -> None:
        self.statusLabel.setText(text)
