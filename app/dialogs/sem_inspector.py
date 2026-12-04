"""SEM / microscope cross-section inspector dialog.

Interactive measurement front-end for
:mod:`src.sem_metrology`: shows the micrograph, overlays the
detected circles (OD, zeta envelope, ring bores / outers) and
editable capillary polygons, and offers six canvas tools:

* **Scale bar** -- two clicks on the bar ends + a bar length in µm.
* **Circle (3 pt)** -- fit a circumcircle to 3 clicked points and
  install it as the selected circular target (``OD_c`` / ``ID_c`` /
  ``D_core``).
* **Edit / Drag** -- drag polygon vertices (<10 px), circle rims
  (<12 px, radius edit) or circle centers (move).
* **Wall caliper** -- press-drag across a wall to see the
  strip-averaged profile, its derivative and the sub-pixel wall
  thickness.
* **Draw polygon** -- click capillary bore / wall vertices for the
  selected ring (``cap1..cap3``) and boundary (Inner / Outer);
  close via double-click, right-click, the start vertex or the
  Finish Polygon button (Esc / Backspace undo).

Known-``OD_c`` calibration derives the pixel size from the detected
outer diameter, and **Auto Select** runs the annotation-aware
polygon pipeline (:func:`estimate_cane_polygons`) to populate the
circles and editable polygons automatically.

The resulting :class:`SemApplyPayload` carries SI metres; ``None``
fields are left untouched by the receiving tab.  Ring bores /
walls are polygon-first (area-equivalent metrics averaged over the
complete inner+outer pairs of each ring) and fall back to the
circular estimates for rings without a polygon pair.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from matplotlib.patches import Circle
from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSpinBox,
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
    calibrate_from_scale_bar,
    estimate_cane_polygons,
    estimate_cross_section,
    fit_circle_3pt,
    inscribed_core_circle,
    measure_wall_profile_subpixel,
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
    ("D_core", "core"),
)

_MODE_HINTS = {
    "pan": "Pan: drag to move (zoom via the toolbar).",
    "bar": "Scale bar: click both ends of the bar.",
    "circle": "Circle: click 3 points on the selected target rim.",
    "drag": "Edit / Drag: drag polygon vertices (<10 px) or circle "
    "rims (<12 px) / centers.",
    "caliper": "Caliper: press on one wall face and drag across.",
    "polygon": "Draw polygon: click vertices; close via double-click, "
    "right-click, the start vertex or Finish Polygon (Esc undoes).",
}

# Vertex grab radius (px) and circle rim grab radius (px).
_VERTEX_GRAB_PX = 10.0
_RIM_GRAB_PX = 12.0


@dataclass(frozen=True)
class SemApplyPayload:
    """Measurements to push into the Scaling tab (SI metres).

    ``stage`` is ``"cane"`` or ``"fiber"``; every other field is
    ``None`` / empty when the user left it unchecked.
    """

    stage: str
    od: float | None = None
    d_core: float | None = None
    n_cap: int | None = None
    ring_bore: tuple[float, ...] = ()
    ring_wall: tuple[float, ...] = ()
    nested: int = 0


def _grid_rows(title: str, rows: list[tuple[str, QWidget]]) -> QGroupBox:
    """A titled group box with a two-column label / widget grid."""
    box = QGroupBox(title)
    layout = QGridLayout(box)
    for r, (label, widget) in enumerate(rows):
        layout.addWidget(QLabel(label), r, 0)
        layout.addWidget(widget, r, 1)
    layout.setColumnStretch(1, 1)
    return box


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
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        # Idempotent app-level no-wheel guard (also covers the dialog's
        # QSpinBox / QDoubleSpinBox / QComboBox widgets).
        install_no_wheel_filter()
        self.setWindowTitle(f"SEM / Microscope Inspector ({stage})")
        self.resize(1120, 760)
        self._image = None if image is None else np.asarray(image, float)
        # Optional RGB source (H, W, 3) for the annotation-aware Auto
        # Select polygon pipeline (estimate_cane_polygons).
        self._rgb = None if rgb is None else np.asarray(rgb, float)
        self._calibration = calibration or ScaleCalibration(None)
        self._stage = "fiber" if stage == "fiber" else "cane"
        self._pixel_size_m = self._calibration.pixel_size_m
        self._estimate: CrossSectionEstimate | None = None
        self._norm: np.ndarray | None = None
        self._norm_y0 = 0
        self._overrides: dict[
            tuple[str, int, int], tuple[float, float, float]
        ] = {}
        # User-drawn circles (e.g. a D_core circle on an estimate that
        # detected none) kept separate from the estimate's circles.
        self._added_circles: list[MeasuredCircle] = []
        # Editable capillary polygons (cap_inner / cap_outer, ring 1-3).
        self._polygons: list[MeasuredPolygon] = []
        self._poly_clicks: list[tuple[float, float]] = []
        self._selected_poly: int | None = None
        self._last_click: tuple[float, float] | None = None
        self._clicks: list[tuple[float, float]] = []
        self._caliper_p0: tuple[float, float] | None = None
        self._caliper_p1: tuple[float, float] | None = None
        self._drag_key: tuple[str, int, int] | None = None
        self._drag_origin: tuple[float, float] | None = None
        self._drag_center: tuple[float, float] | None = None
        self._drag_radius = 0.0
        self._drag_rim = False
        self._drag_poly: int | None = None
        self._drag_vertex: int | None = None
        self._mode = "pan"
        self._build_ui()
        if self._image is not None:
            self._detect()

    # -- UI construction ------------------------------------------------------
    def _build_ui(self) -> None:
        # Figures first: style_dark_figure also fixes Matplotlib fonts.
        self.figure = Figure(figsize=(7.2, 7.2))
        self.canvas = FigureCanvasQTAgg(self.figure)
        self._ax = self.figure.add_subplot(111)
        self.navToolbar = NavigationToolbar2QT(self.canvas, self)
        self.profileFigure = Figure(figsize=(7.2, 2.4))
        self.profileCanvas = FigureCanvasQTAgg(self.profileFigure)
        self._prof_ax = self.profileFigure.add_subplot(211)
        self._prof_dax = self.profileFigure.add_subplot(212)
        style_dark_figure(self.figure, [self._ax])
        style_dark_figure(
            self.profileFigure, [self._prof_ax, self._prof_dax]
        )
        self.profileCanvas.setMinimumHeight(170)

        # Canvas tools (exclusive).
        self.toolPan = QPushButton("Pan")
        self.toolBar = QPushButton("Scale bar")
        self.toolCircle = QPushButton("Circle (3 pt)")
        self.toolDrag = QPushButton("Edit / Drag")
        self.toolCaliper = QPushButton("Wall caliper")
        self.toolPolygon = QPushButton("Draw Polygon")
        self.circleTargetCombo = QComboBox()
        self.circleTargetCombo.addItems(
            tuple(label for label, _kind in _CIRCLE_TARGETS)
        )
        self.circleTargetCombo.setToolTip(
            "Circular target installed by Circle (3 pt) and rim-dragged "
            "by Edit / Drag"
        )
        self._tool_group = QButtonGroup(self)
        for btn, tid in (
            (self.toolPan, 0),
            (self.toolBar, 1),
            (self.toolCircle, 2),
            (self.toolDrag, 3),
            (self.toolCaliper, 4),
            (self.toolPolygon, 5),
        ):
            btn.setCheckable(True)
            self._tool_group.addButton(btn, tid)
        self.toolPan.setChecked(True)
        self._tool_group.idClicked.connect(self._on_tool)
        tools_box = QGroupBox("Canvas tools")
        tools_grid = QGridLayout(tools_box)
        tools_grid.addWidget(self.toolPan, 0, 0)
        tools_grid.addWidget(self.toolBar, 0, 1)
        tools_grid.addWidget(self.toolCircle, 1, 0)
        tools_grid.addWidget(self.circleTargetCombo, 1, 1)
        tools_grid.addWidget(self.toolDrag, 2, 0)
        tools_grid.addWidget(self.toolPolygon, 2, 1)
        tools_grid.addWidget(self.toolCaliper, 3, 0, 1, 2)

        # Detection controls.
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
        self.ncapHintSpin = QSpinBox()
        self.ncapHintSpin.setRange(0, 12)
        self.ncapHintSpin.setValue(0)
        self.ncapHintSpin.setSpecialValueText("auto")
        self.ncapHintSpin.setLocale(QLocale.c())
        self.nestedSpin = QSpinBox()
        self.nestedSpin.setRange(1, 3)
        self.nestedSpin.setValue(1)
        self.nestedSpin.setLocale(QLocale.c())
        self.redetectButton = QPushButton("Re-detect")
        self.autoSelectButton = QPushButton("Auto Select")
        self.autoSelectButton.setToolTip(
            "Run the annotation-aware polygon pipeline "
            "(estimate_cane_polygons) and populate OD_c / ID_c / D_core "
            "circles plus editable cap1..3 inner/outer polygons"
        )
        det_box = _grid_rows(
            "Detection",
            [
                ("Polarity", self.polarityCombo),
                ("p_low", self.plowSpin),
                ("p_high", self.phighSpin),
                ("n_cap hint", self.ncapHintSpin),
                ("Nested rings", self.nestedSpin),
            ],
        )
        det_grid = det_box.layout()
        assert isinstance(det_grid, QGridLayout)
        det_buttons = QHBoxLayout()
        det_buttons.addWidget(self.redetectButton)
        det_buttons.addWidget(self.autoSelectButton)
        det_grid.addLayout(det_buttons, 5, 0, 1, 2)

        # Calibration controls.
        self.barLengthEdit = make_double_edit(
            50.0, 0.0, 1e5, tooltip="Scale-bar length (µm)"
        )
        self.knownOdEdit = make_double_edit(
            3.8, 0.0, 1e3, tooltip="Known cane outer diameter OD_c (mm)"
        )
        self.knownOdApplyButton = QPushButton("Apply")
        self.knownOdApplyButton.setToolTip(
            "Derive the pixel size from the known physical OD_c and "
            "the detected outer-diameter circle"
        )
        self.pixelSizeLabel = QLabel("not calibrated")
        self.pixelSizeLabel.setWordWrap(True)
        cal_box = QGroupBox("Calibration")
        cal_grid = QGridLayout(cal_box)
        cal_grid.addWidget(QLabel("Bar length (µm)"), 0, 0)
        cal_grid.addWidget(self.barLengthEdit, 0, 1)
        cal_grid.addWidget(QLabel("Known OD_c (mm)"), 1, 0)
        cal_grid.addWidget(self.knownOdEdit, 1, 1)
        cal_grid.addWidget(self.knownOdApplyButton, 1, 2)
        cal_grid.addWidget(self.pixelSizeLabel, 2, 0, 1, 3)
        cal_grid.setColumnStretch(1, 1)

        # Capillary polygon controls.
        self.polyRingCombo = QComboBox()
        self.polyRingCombo.addItems(("cap1", "cap2", "cap3"))
        self.polyBoundaryCombo = QComboBox()
        self.polyBoundaryCombo.addItems(("Inner (ID)", "Outer (OD)"))
        self.finishPolyButton = QPushButton("Finish Polygon")
        self.deletePolyButton = QPushButton("Delete Polygon")
        self.clearRingButton = QPushButton("Clear Ring")
        poly_box = QGroupBox("Capillary polygons")
        poly_grid = QGridLayout(poly_box)
        poly_grid.addWidget(QLabel("Ring"), 0, 0)
        poly_grid.addWidget(self.polyRingCombo, 0, 1)
        poly_grid.addWidget(QLabel("Boundary"), 1, 0)
        poly_grid.addWidget(self.polyBoundaryCombo, 1, 1)
        poly_buttons = QHBoxLayout()
        poly_buttons.addWidget(self.finishPolyButton)
        poly_buttons.addWidget(self.deletePolyButton)
        poly_grid.addLayout(poly_buttons, 2, 0, 1, 2)
        poly_grid.addWidget(self.clearRingButton, 3, 0, 1, 2)
        poly_grid.setColumnStretch(1, 1)

        # Apply-to-tab checkboxes.
        self.applyOdCheck = QCheckBox("OD (outer diameter)")
        self.applyCoreCheck = QCheckBox("D_core (core diameter)")
        self.applyNcapCheck = QCheckBox("n_cap (capillary count)")
        self.applyRingDChecks = [
            QCheckBox(f"d_{i + 1} (ring {i + 1} bore)") for i in range(3)
        ]
        self.applyRingTChecks = [
            QCheckBox(f"t_{i + 1} (ring {i + 1} wall)") for i in range(3)
        ]
        self.applyOdCheck.setChecked(True)
        self.applyCoreCheck.setChecked(True)
        self.applyNcapCheck.setChecked(True)
        self.applyRingDChecks[0].setChecked(True)
        self.applyRingTChecks[0].setChecked(True)
        self.wallOnlyButton = QPushButton("Wall thicknesses only")
        self.selectAllButton = QPushButton("Select all")
        apply_box = QGroupBox(f"Apply to {self._stage} tab")
        apply_layout = QVBoxLayout(apply_box)
        for check in (
            self.applyOdCheck,
            self.applyCoreCheck,
            self.applyNcapCheck,
            *self.applyRingDChecks,
            *self.applyRingTChecks,
        ):
            apply_layout.addWidget(check)
        apply_buttons = QHBoxLayout()
        apply_buttons.addWidget(self.wallOnlyButton)
        apply_buttons.addWidget(self.selectAllButton)
        apply_layout.addLayout(apply_buttons)

        # Summary + status.
        self.infoLabel = QLabel("No analysis yet.")
        self.infoLabel.setWordWrap(True)
        self.infoLabel.setFont(QFont(mono_font_family(), 9))
        info_box = QGroupBox("Estimate")
        info_layout = QVBoxLayout(info_box)
        info_layout.addWidget(self.infoLabel)
        self.statusLabel = QLabel("Ready.")
        self.statusLabel.setWordWrap(True)

        self.buttonBox = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok
            | QDialogButtonBox.StandardButton.Cancel
        )

        # Layout.
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.addWidget(tools_box)
        left_layout.addWidget(det_box)
        left_layout.addWidget(cal_box)
        left_layout.addWidget(poly_box)
        left_layout.addWidget(apply_box)
        left_layout.addWidget(info_box)
        left_layout.addWidget(self.statusLabel)
        left_layout.addStretch(1)

        right = QWidget()
        right_layout = QVBoxLayout(right)
        right_layout.addWidget(self.navToolbar)
        right_layout.addWidget(self.canvas, stretch=1)
        right_layout.addWidget(self.profileCanvas)

        splitter = QSplitter(Qt.Orientation.Horizontal)
        splitter.addWidget(wrap_scroll(left))
        splitter.addWidget(right)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        layout = QVBoxLayout(self)
        layout.addWidget(splitter)
        layout.addWidget(self.buttonBox)

        # Signal wiring.
        self.redetectButton.clicked.connect(self._detect)
        self.autoSelectButton.clicked.connect(self._auto_select)
        self.knownOdApplyButton.clicked.connect(self._apply_known_od)
        self.finishPolyButton.clicked.connect(self._finish_polygon)
        self.deletePolyButton.clicked.connect(self._delete_polygon)
        self.clearRingButton.clicked.connect(self._clear_ring)
        self.wallOnlyButton.clicked.connect(
            lambda: self._set_apply(walls_only=True)
        )
        self.selectAllButton.clicked.connect(
            lambda: self._set_apply(walls_only=False)
        )
        self.buttonBox.accepted.connect(self.accept)
        self.buttonBox.rejected.connect(self.reject)
        self.canvas.mpl_connect("button_press_event", self._on_press)
        self.canvas.mpl_connect("motion_notify_event", self._on_motion)
        self.canvas.mpl_connect("button_release_event", self._on_release)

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
                n_cap_hint=self.ncapHintSpin.value() or None,
                nested_hint=self.nestedSpin.value(),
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
        if calibration is not None:
            self._calibration = calibration
            if calibration.pixel_size_m:
                self._pixel_size_m = calibration.pixel_size_m
        n_rings = len(estimate.ring_bore_px)
        target = min(3, n_rings) if n_rings else 1
        poly_rings = {p.ring for p in self._polygons if 1 <= p.ring <= 3}
        for ring in sorted(poly_rings):
            # Detected polygon pairs opt their rings into the payload
            # (circles-only rings keep their manual checkbox state).
            self.applyRingDChecks[ring - 1].setChecked(True)
            self.applyRingTChecks[ring - 1].setChecked(True)
            target = max(target, ring)
        self.nestedSpin.setValue(max(1, target))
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
        self._pixel_size_m = cal.pixel_size_m
        self._calibration = cal
        self._update_info()
        self._set_status(f"Calibrated: {cal.pixel_size_m * 1e6:.4f} µm/px.")

    # -- canvas interaction --------------------------------------------------
    def _on_tool(self, tool_id: int) -> None:
        modes = {
            0: "pan",
            1: "bar",
            2: "circle",
            3: "drag",
            4: "caliper",
            5: "polygon",
        }
        self._mode = modes.get(tool_id, "pan")
        self._clicks.clear()
        self._poly_clicks.clear()
        self._caliper_p0 = None
        self._caliper_p1 = None
        self._drag_key = None
        self._drag_poly = None
        self._drag_vertex = None
        self._drag_rim = False
        if self._mode == "pan":
            self.navToolbar.pan()
        elif self.navToolbar.mode:
            if self.navToolbar.mode.startswith("pan"):
                self.navToolbar.pan()
            elif self.navToolbar.mode.startswith("zoom"):
                self.navToolbar.zoom()
        self._set_status(_MODE_HINTS.get(self._mode, ""))

    def keyPressEvent(self, event) -> None:
        """Esc / Backspace undo a polygon vertex (Esc twice cancels)."""
        if self._mode == "polygon" and event.key() in (
            Qt.Key.Key_Escape,
            Qt.Key.Key_Backspace,
        ):
            if self._poly_clicks:
                self._poly_clicks.pop()
                self._render()
                event.accept()
                return
            if event.key() == Qt.Key.Key_Escape:
                self.toolPan.setChecked(True)
                self._on_tool(0)
                event.accept()
                return
        super().keyPressEvent(event)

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
        if (
            self._mode == "polygon"
            and button == 1
            and getattr(event, "dblclick", False)
        ):
            # A double-click re-presses the last vertex: drop the
            # duplicate before closing.
            if self._poly_clicks:
                self._poly_clicks.pop()
            self._finish_polygon()
            self._render()
            return
        if button != 1:
            return
        if self._mode == "bar":
            self._clicks.append((x, y))
            if len(self._clicks) >= 2:
                self._finish_scale_bar()
            self._render()
        elif self._mode == "circle":
            self._clicks.append((x, y))
            if len(self._clicks) >= 3:
                self._finish_circle(x, y)
            self._render()
        elif self._mode == "polygon":
            near_start = (
                len(self._poly_clicks) >= 3
                and math.hypot(
                    x - self._poly_clicks[0][0],
                    y - self._poly_clicks[0][1],
                )
                < _VERTEX_GRAB_PX
            )
            if near_start:
                self._finish_polygon()
            else:
                self._poly_clicks.append((x, y))
            self._render()
        elif self._mode == "caliper":
            self._caliper_p0 = (x, y)
            self._caliper_p1 = None
            self._render()
        elif self._mode == "drag":
            vertex = self._nearest_polygon_vertex(x, y)
            if vertex is not None:
                self._drag_poly, self._drag_vertex = vertex
                self._selected_poly = vertex[0]
                return
            inside = self._polygon_at(x, y)
            if inside is not None:
                self._selected_poly = inside
                return
            circle = self._circle_grab(x, y)
            if circle is None:
                return
            self._drag_key = (circle.kind, circle.ring, circle.azimuth)
            self._drag_origin = (x, y)
            self._drag_center = (circle.xc, circle.yc)
            self._drag_radius = circle.r
            self._drag_rim = (
                abs(math.hypot(circle.xc - x, circle.yc - y) - circle.r)
                <= _RIM_GRAB_PX
            )

    def _on_motion(self, event) -> None:
        if event.xdata is None or event.ydata is None:
            return
        x, y = float(event.xdata), float(event.ydata)
        if self._mode == "caliper" and self._caliper_p0 is not None:
            self._caliper_p1 = (x, y)
            self._render()
        elif (
            self._mode == "drag"
            and self._drag_poly is not None
            and self._drag_vertex is not None
        ):
            verts = self._polygons[self._drag_poly].vertices
            verts[self._drag_vertex, 0] = x
            verts[self._drag_vertex, 1] = y
            self._render()
        elif (
            self._mode == "drag"
            and self._drag_key is not None
            and self._drag_center is not None
        ):
            if self._drag_rim:
                radius = math.hypot(
                    x - self._drag_center[0], y - self._drag_center[1]
                )
                self._overrides[self._drag_key] = (
                    self._drag_center[0],
                    self._drag_center[1],
                    radius,
                )
            elif self._drag_origin is not None:
                dx = x - self._drag_origin[0]
                dy = y - self._drag_origin[1]
                self._overrides[self._drag_key] = (
                    self._drag_center[0] + dx,
                    self._drag_center[1] + dy,
                    self._drag_radius,
                )
            self._render()

    def _on_release(self, event) -> None:
        if event.button != 1:
            return
        if self._mode == "caliper" and self._caliper_p1 is not None:
            self._run_caliper()
        if self._drag_poly is not None:
            self._update_info()
        self._drag_key = None
        self._drag_origin = None
        self._drag_center = None
        self._drag_poly = None
        self._drag_vertex = None
        self._drag_rim = False

    def _finish_scale_bar(self) -> None:
        p0, p1 = self._clicks[0], self._clicks[1]
        self._clicks.clear()
        try:
            length_m = read_double(self.barLengthEdit) * 1e-6
            pxm = calibrate_from_scale_bar(p0, p1, length_m)
        except ValueError as exc:
            self._set_status(f"Scale-bar error: {exc}")
            return
        self._pixel_size_m = pxm
        self._calibration = ScaleCalibration(
            pxm, "scale_bar", "2-click scale bar"
        )
        self._update_info()
        self._set_status(f"Calibrated: {pxm * 1e6:.4f} µm/px.")

    def _finish_circle(self, x: float, y: float) -> None:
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
        best_d = _VERTEX_GRAB_PX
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
        clicks = self._poly_clicks
        self._poly_clicks = []
        if len(clicks) < 3:
            self._set_status("Polygon needs at least 3 vertices.")
            self._render()
            return
        ring = self.polyRingCombo.currentIndex() + 1
        kind = (
            "cap_inner"
            if self.polyBoundaryCombo.currentIndex() == 0
            else "cap_outer"
        )
        index = sum(
            1 for p in self._polygons if p.ring == ring and p.kind == kind
        )
        self._polygons.append(
            MeasuredPolygon(kind, ring, index, np.asarray(clicks, float))
        )
        if 1 <= ring <= 3:
            # Tracing a polygon opts that ring into the payload; the
            # user may still uncheck it manually afterwards.
            self.applyRingDChecks[ring - 1].setChecked(True)
            self.applyRingTChecks[ring - 1].setChecked(True)
            self.nestedSpin.setValue(max(self.nestedSpin.value(), ring))
        self._selected_poly = len(self._polygons) - 1
        self._update_info()
        self._render()
        self._set_status(
            f"Added {self.polyBoundaryCombo.currentText()} polygon for "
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
        if partner is not None:
            self._polygons.pop(partner)
            if partner < idx:
                idx -= 1
            self._polygons.pop(idx)
        else:
            self._polygons.pop(idx)
        self._selected_poly = None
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
        self._polygons = [p for p in self._polygons if p.ring != ring]
        self._selected_poly = None
        self._reindex_polygons()
        self._update_info()
        self._render()
        self._set_status(
            f"Cleared {before - len(self._polygons)} polygon(s) "
            f"from ring {ring}."
        )

    # -- caliper -----------------------------------------------------------------
    def _run_caliper(self) -> None:
        p0, p1 = self._caliper_p0, self._caliper_p1
        if p0 is None or p1 is None:
            return
        if self._norm is None:
            self._set_status("Caliper needs a loaded image.")
            return
        dx, dy = p1[0] - p0[0], p1[1] - p0[1]
        length = math.hypot(dx, dy)
        if length < 8.0:
            return
        profile = measure_wall_profile_subpixel(
            self._norm, (p0[0], p0[1] - self._norm_y0), (dx, dy), length
        )
        self._plot_profile(profile)
        if profile.thickness_px is None:
            self._set_status("Caliper: no wall resolved along the drag.")
            return
        if self._pixel_size_m:
            um = profile.thickness_px * self._pixel_size_m * 1e6
            self._set_status(
                f"Caliper: wall = {um:.3f} µm "
                f"({profile.thickness_px:.2f} px)."
            )
        else:
            self._set_status(
                f"Caliper: wall = {profile.thickness_px:.2f} px."
            )

    def _plot_profile(self, profile) -> None:
        self._prof_ax.clear()
        self._prof_dax.clear()
        s = profile.s
        self._prof_ax.plot(s, profile.intensity, color=CYAN, lw=1.4)
        self._prof_ax.set_ylabel("I(s)")
        for edge in profile.edge_positions:
            if math.isfinite(edge):
                self._prof_ax.axvline(edge, color=PINK, lw=0.9, ls="--")
        self._prof_dax.plot(s, profile.derivative, color=AMBER, lw=1.2)
        self._prof_dax.set_ylabel("dI/ds")
        self._prof_dax.set_xlabel("s (px)")
        style_dark_figure(
            self.profileFigure, [self._prof_ax, self._prof_dax]
        )
        self.profileFigure.tight_layout()
        self.profileCanvas.draw_idle()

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

    def _nearest_circle(self, x: float, y: float) -> MeasuredCircle | None:
        best = None
        best_gap = 1e18
        for c in self._effective_circles():
            gap = abs(math.hypot(c.xc - x, c.yc - y) - c.r)
            if gap < best_gap:
                best_gap = gap
                best = c
        if best is None or best_gap > 15.0:
            return None
        return best

    def _circle_grab(self, x: float, y: float) -> MeasuredCircle | None:
        """Circle to drag: near-rim (<12 px) or the containing circle."""
        circles = self._effective_circles()
        best = None
        best_gap = _RIM_GRAB_PX
        for c in circles:
            gap = abs(math.hypot(c.xc - x, c.yc - y) - c.r)
            if gap < best_gap:
                best_gap = gap
                best = c
        if best is not None:
            return best
        inside = [
            c
            for c in circles
            if math.hypot(c.xc - x, c.yc - y) <= c.r
        ]
        if inside:
            return min(inside, key=lambda c: c.r)
        return None

    def _render(self) -> None:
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
        if self._caliper_p0 is not None:
            end = self._caliper_p1 or self._caliper_p0
            self._ax.plot(
                [self._caliper_p0[0], end[0]],
                [self._caliper_p0[1], end[1]],
                "-",
                color=RED,
                lw=1.4,
            )
        if self._image is None and (circles or self._polygons):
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
        self._ax.set_aspect("equal")
        style_dark_figure(self.figure, [self._ax])
        self.canvas.draw_idle()

    # -- info / payload --------------------------------------------------------
    def _update_info(self) -> None:
        est = self._estimate
        pxm = self._pixel_size_m

        def length(px: float) -> str:
            return f"{px * pxm * 1e6:.2f} µm" if pxm else f"{px:.1f} px"

        lines: list[str] = []
        if pxm:
            lines.append(
                f"pixel size: {pxm * 1e6:.4f} µm/px "
                f"({self._calibration.method})"
            )
        else:
            lines.append(
                "pixel size: not calibrated (scale bar or known OD_c)"
            )
        if est is None:
            lines.append("analysis : none yet")
        else:
            lines.append(f"OD       : {length(est.od_px)}")
            lines.append(f"zeta     : {length(est.zeta_px)}")
            if math.isfinite(est.d_core_px):
                lines.append(f"D_core   : {length(est.d_core_px)}")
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

    def payload(self) -> SemApplyPayload:
        """The checked measurements as a :class:`SemApplyPayload`."""
        est = self._estimate
        if est is None or not self._pixel_size_m:
            return SemApplyPayload(stage=self._stage, nested=0)
        pxm = self._pixel_size_m
        circles = self._effective_circles()
        od = None
        if self.applyOdCheck.isChecked():
            c = next((k for k in circles if k.kind == "od"), None)
            od = (2.0 * c.r if c is not None else est.od_px) * pxm
        d_core = None
        if self.applyCoreCheck.isChecked():
            # Polygon-first: the core inscribed in the ring-1 outer
            # polygons; then the (possibly user-drawn) core circle;
            # then the circular zeta - ring-1-outer estimate.
            outer1 = [
                p.vertices
                for p in self._polygons
                if p.ring == 1 and p.kind == "cap_outer"
            ]
            if outer1:
                r_core = inscribed_core_circle(est.center_px, outer1)
                if math.isfinite(r_core):
                    d_core = 2.0 * r_core * pxm
            if d_core is None:
                core_c = next(
                    (k for k in circles if k.kind == "core"), None
                )
                if core_c is not None:
                    d_core = 2.0 * core_c.r * pxm
            if d_core is None:
                ze = next(
                    (k for k in circles if k.kind == "zeta"), None
                )
                r1 = [
                    k.r
                    for k in circles
                    if k.kind == "ring_outer" and k.ring == 1
                ]
                if ze is not None and r1:
                    d_core = (
                        2.0 * ze.r - 2.0 * float(np.mean(r1))
                    ) * pxm
                elif math.isfinite(est.d_core_px):
                    d_core = est.d_core_px * pxm
        n_cap = None
        if self.applyNcapCheck.isChecked():
            # >= 3 traced cap1 pairs override the count; fewer
            # representative tubes keep the detected / hinted n_cap.
            pairs1 = len(self._ring_pairs(1))
            n_cap = pairs1 if pairs1 >= 3 else int(est.n_cap)
        ring_bores: list[float] = []
        ring_walls: list[float] = []
        touched = 0
        for i in range(3):
            # Polygon-first per ring, circular fallback when the ring
            # has no complete inner+outer polygon pair.
            d_poly, t_poly = self._ring_polygon_metrics(i + 1)
            bore = d_poly if d_poly is not None else self._ring_bore_px(
                i + 1
            )
            wall = t_poly if t_poly is not None else self._ring_wall_px(
                i + 1
            )
            want_d = self.applyRingDChecks[i].isChecked()
            want_t = self.applyRingTChecks[i].isChecked()
            has_d = want_d and bore is not None
            has_t = want_t and wall is not None
            if has_d or has_t:
                touched += 1
                if has_d:
                    ring_bores.append(float(bore) * pxm)
                if has_t:
                    ring_walls.append(float(wall) * pxm)
        return SemApplyPayload(
            stage=self._stage,
            od=od,
            d_core=d_core,
            n_cap=n_cap,
            ring_bore=tuple(ring_bores),
            ring_wall=tuple(ring_walls),
            nested=touched,
        )

    def _set_apply(self, walls_only: bool) -> None:
        self.applyOdCheck.setChecked(not walls_only)
        self.applyCoreCheck.setChecked(not walls_only)
        self.applyNcapCheck.setChecked(not walls_only)
        for check in self.applyRingDChecks:
            check.setChecked(not walls_only)
        for check in self.applyRingTChecks:
            check.setChecked(True)

    def _set_status(self, text: str) -> None:
        self.statusLabel.setText(text)
