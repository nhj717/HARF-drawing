"""Interactive 2D fiber cross-section renderer (the "Schematic" view).

A Matplotlib axes (equal aspect, dark cyberpunk background) linked to a
``zmSlider`` scrubbing the axial position ``z`` over ``[0, z_end]``.  At
each index the renderer draws:

* the neon cyan jacket annulus (outer radius ``R(z)``, bore ``r(z)``),
* ``N_cap`` capillaries of ring 1 tangent inside the jacket bore wall,
* nested rings ``2..N_nested`` (exactly ONE tube per azimuth per ring,
  radially outer-tangent inside the parent bore, matching the MATLAB
  ``HARF_drawing.mlapp`` schematic), tinted pink (ring 1), green
  (ring 2), amber (ring 3).

Rendering is memoized on ``(result identity, slider index)`` and the
raster draw is deferred to ``showEvent`` while the widget is hidden, so
tab switches with unchanged state cost no Matplotlib rasterization.

A compact dark control strip (``nav_row``) provides interactive pan /
box-zoom (driven by a hidden native ``NavigationToolbar2QT``), ``+`` /
``-`` zoom steps, ``Reset`` (also double-click), a live cursor
coordinate readout and Ctrl/Cmd + wheel cursor-centred zoom.  Plain
wheel in neutral mode keeps scrolling the enclosing scroll area; user
zoom/pan survives live geometry updates and resets on ``reset_view()``
or a display-unit change.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from matplotlib.backends.backend_qtagg import (
    FigureCanvasQTAgg,
    NavigationToolbar2QT,
)
from matplotlib.figure import Figure
from matplotlib.patches import Circle, Ellipse, Wedge
from matplotlib.ticker import MaxNLocator
from PySide6.QtCore import QEvent, QObject, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from app.theme import (
    BG_DARK,
    CYAN,
    CYAN_DARK,
    RING_FACE_COLORS,
    SURFACE_LOWEST,
    TEXT_MUTED,
    mono_font_family,
)
from app.widgets._mpl_base import DeferredMplMixin, cleanup_mpl_canvas
from app.widgets.no_wheel import forward_wheel_to_scroll_area
from src.models import SimulationResult
from src.physics import elliptical_wall_and_axes

__all__ = ["CrossSectionCanvas", "compute_capillary_centers"]

_SLIDER_STEPS = 1000
_ZOOM_STEP = 1.35
# Cane outer-boundary (OD_c) styling: bright warning red / coral when
# the cane physically collides with the jacket bore, muted light grey
# when it fits (r_env stays the inner cane bore boundary).
_DANGER = "#f87171"
_MUTED_GREY = "#94a3b8"
_NAV_QSS = (
    "QPushButton { color: #b9caca; background: #1c1f2a; "
    "border: 1px solid #3a494a; border-radius: 3px; "
    "padding: 2px 7px; font-size: 11px; } "
    "QPushButton:hover { border-color: #00f5ff; } "
    "QPushButton:checked { color: #00f5ff; border-color: #00f5ff; "
    "background: #003739; font-weight: 600; } "
)


def compute_capillary_centers(
    r: float,
    Rc: Sequence[float],
    rc: Sequence[float],
    n_cap: int,
) -> list[list[tuple[float, float]]]:
    """Center positions of the nested capillary rings (``.mlapp`` rule).

    Matches ``HARF_drawing.mlapp`` exactly: for each azimuth
    ``theta_k = 2*pi*k / n_cap`` (``k = 0..n_cap-1``) exactly ONE
    capillary per ring is drawn, radially outer-tangent:

    * ring 1 sits inside the jacket bore wall:
      ``rho_0 = r - Rc[0]``,
    * ring ``i`` sits inside ring ``i-1``'s bore, along the same
      azimuth: ``rho_i = rho_{i-1} + rc[i-1] - Rc[i]``.

    Returns one list of ``n_cap`` centers per ring (so a 3-ring
    6-capillary fiber yields ``[6, 6, 6]`` centers, never
    ``6 + 36 + 216``).  Rings stop at the first non-nested / invalid
    geometry (``Rc[i] > rc[i-1]``, non-positive or non-finite radii).
    """
    n_rings = min(len(Rc), len(rc))
    rings: list[list[tuple[float, float]]] = []
    rho = float(r)
    host_bore = float(r)
    for i in range(n_rings):
        rc_o = float(Rc[i])
        rc_i = float(rc[i])
        if not (math.isfinite(rc_o) and math.isfinite(rc_i)):
            break
        if rc_o <= 0.0 or rc_i <= 0.0 or rc_o > host_bore:
            break
        rho = (float(r) - rc_o) if i == 0 else (
            rho + float(rc[i - 1]) - rc_o
        )
        if not math.isfinite(rho) or rho < 0.0:
            break
        rings.append([
            (rho * math.cos(theta), rho * math.sin(theta))
            for theta in (
                2.0 * math.pi * k / n_cap for k in range(int(n_cap))
            )
        ])
        host_bore = rc_i
    return rings


class CrossSectionCanvas(DeferredMplMixin, QWidget):
    """Slider-scrubbed fiber cross-section view (neon schematic)."""

    def __init__(
        self, parent: QWidget | None = None, *, result_unit: str = "µm"
    ) -> None:
        super().__init__(parent)
        self._result_unit = "mm" if result_unit == "mm" else "µm"
        self._result: SimulationResult | None = None
        self._result_ref: SimulationResult | None = None
        self._index = 0
        self._last_state_key: tuple | None = None
        self._dirty_draw = False
        # Interactive view state: user zoom / pan survives live geometry
        # updates in the same unit, and resets on reset_view(),
        # double-click or a display-unit change.
        self._user_zoomed = False
        self._default_xlim: tuple[float, float] | None = None
        self._default_ylim: tuple[float, float] | None = None
        self._user_xlim = (-1.0, 1.0)
        self._user_ylim = (-1.0, 1.0)
        self._last_unit: str | None = None
        self._active_unit = ""

        self.figure = Figure(dpi=100)
        self.figure.patch.set_facecolor(BG_DARK)
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.ax = self.figure.add_subplot(111)
        self.ax.set_aspect("equal")
        # One-time static layout (no tight_layout on every refresh).
        # Generous left / bottom margins so the axis-label + tick-label
        # scales and the 10.5 pt padded title never clip the figure
        # (verified inside [0.01, 0.99] at both 442x420 and 560x460).
        self.figure.subplots_adjust(
            left=0.18, right=0.94, top=0.87, bottom=0.15
        )

        self.zmSlider = QSlider(Qt.Horizontal)
        self.zmSlider.setRange(0, _SLIDER_STEPS)
        self.zmSlider.setEnabled(False)
        self.zmSlider.valueChanged.connect(self._on_slider)
        self.z_label = QLabel("z = -- mm")
        self.z_label.setStyleSheet(
            f"color: {TEXT_MUTED}; font-family: '{mono_font_family()}';"
        )

        self.slider_row = QWidget()
        slider_row = QHBoxLayout(self.slider_row)
        slider_row.setContentsMargins(0, 0, 0, 0)
        slider_row.addWidget(QLabel("z position:"))
        slider_row.addWidget(self.zmSlider, stretch=1)
        slider_row.addWidget(self.z_label)

        # -- interactive pan / zoom control strip ------------------------
        # A hidden native NavigationToolbar2QT drives real Matplotlib
        # click-drag pan and aspect-preserving rubber-band box zoom, so
        # the compact dark buttons below never show the default light
        # toolbar icons.
        self._mpl_toolbar = NavigationToolbar2QT(self.canvas, self)
        self._mpl_toolbar.hide()
        self.panBtn = QPushButton("Pan")
        self.panBtn.setCheckable(True)
        self.zoomBtn = QPushButton("Box Zoom")
        self.zoomBtn.setCheckable(True)
        self.zoomInBtn = QPushButton("+")
        self.zoomOutBtn = QPushButton("\u2212")
        self.resetBtn = QPushButton("Reset")
        self.panBtn.setToolTip("Click-drag to pan the view")
        self.zoomBtn.setToolTip("Drag a rubber-band box to zoom")
        self.zoomInBtn.setToolTip("Zoom in around the view centre")
        self.zoomOutBtn.setToolTip("Zoom out around the view centre")
        self.resetBtn.setToolTip("Restore the default view (or double-click)")
        self.coordLabel = QLabel("x = --, y = --")
        # Fixed-height, horizontally-ignored readout: hover text
        # changes can never push the nav row or resize the canvas.
        self.coordLabel.setSizePolicy(
            QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed
        )
        self.coordLabel.setWordWrap(False)
        self.coordLabel.setAlignment(
            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        self.coordLabel.setStyleSheet(
            f"color: {TEXT_MUTED}; "
            f"font-family: '{mono_font_family()}'; font-size: 11px;"
        )
        self.nav_row = QWidget()
        self.nav_row.setSizePolicy(
            QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed
        )
        self.nav_row.setStyleSheet(_NAV_QSS)
        nav_row = QHBoxLayout(self.nav_row)
        nav_row.setContentsMargins(0, 0, 0, 0)
        nav_row.setSpacing(4)
        for btn in (
            self.panBtn, self.zoomBtn, self.zoomInBtn,
            self.zoomOutBtn, self.resetBtn,
        ):
            nav_row.addWidget(btn)
        nav_row.addWidget(self.coordLabel, stretch=1)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(self.nav_row)
        layout.addWidget(self.slider_row)
        self.panBtn.toggled.connect(self._on_pan_toggled)
        self.zoomBtn.toggled.connect(self._on_zoom_toggled)
        # ``_zoom_at`` scales the limit span by ``factor``: a factor
        # < 1 narrows the span (zoom IN), > 1 widens it (zoom OUT).
        self.zoomInBtn.clicked.connect(
            lambda: self._zoom_center(1.0 / _ZOOM_STEP)
        )
        self.zoomOutBtn.clicked.connect(
            lambda: self._zoom_center(_ZOOM_STEP)
        )
        self.resetBtn.clicked.connect(self.reset_view)
        self._cleaned_up = False
        self._mpl_cids: list[int] = [
            self.canvas.mpl_connect("motion_notify_event", self._on_motion),
            self.canvas.mpl_connect("scroll_event", self._on_scroll),
            self.canvas.mpl_connect(
                "button_press_event", self._on_button_press
            ),
        ]
        # Plain wheel in neutral mode must reach the enclosing
        # QScrollArea instead of being swallowed by the canvas.
        self.canvas.installEventFilter(self)
        self._draw_empty()

    def cleanup(self) -> None:
        """Disconnect Matplotlib callbacks and close the figure/canvas."""
        cleanup_mpl_canvas(self)

    def _apply_limits(
        self, x0: float, x1: float, y0: float, y1: float
    ) -> None:
        """Set all four axis limits in one go."""
        self.ax.set_xlim(x0, x1)
        self.ax.set_ylim(y0, y1)

    def _clear_axes(self, reset_view: bool = False) -> None:
        """Clear the axes, carrying the user view across the reset.

        Every render ends by applying the recorded default limits, so
        any view that differs from them at the next clear can only
        come from interactive pan / box zoom (the hidden nav toolbar)
        and is preserved.  ``reset_view=True`` (unit change or a fresh
        result) drops the user view instead.
        """
        if reset_view:
            self._user_zoomed = False
        else:
            self._save_user_view()
        self.ax.clear()
        self.ax.set_aspect("equal")

    def _save_user_view(self) -> None:
        self._user_xlim = self.ax.get_xlim()
        self._user_ylim = self.ax.get_ylim()
        if (
            not self._user_zoomed
            and self._default_xlim is not None
            and self._default_ylim is not None
            and (
                self._user_xlim != self._default_xlim
                or self._user_ylim != self._default_ylim
            )
        ):
            # Interactive pan / box zoom from the hidden nav toolbar.
            self._user_zoomed = True

    def _apply_user_reset(self) -> None:
        """Drop the user view and re-apply the recorded defaults."""
        self._user_zoomed = False
        if self._default_xlim is not None:
            self._apply_limits(
                *self._default_xlim, *self._default_ylim
            )

    # -- public -----------------------------------------------------------
    def set_result(self, result: SimulationResult | None) -> None:
        """Install a new result and reset the slider to ``z = 0``."""
        self._result = result
        self._result_ref = result
        self._last_state_key = None
        self._apply_user_reset()
        if result is None or len(result.z) < 2 or result.z_end <= 0.0:
            self.zmSlider.setEnabled(False)
            self.zmSlider.setValue(0)
            self.z_label.setText("z = -- mm")
            self._draw_empty()
            return
        self.zmSlider.setEnabled(True)
        self.zmSlider.setValue(0)
        self._index = 0
        self.slider_row.show()
        self._refresh()

    @property
    def current_index(self) -> int:
        return self._index

    # -- interactive view controls -----------------------------------------
    def _on_pan_toggled(self, checked: bool) -> None:
        """Toggle native Matplotlib pan mode (mutually exclusive)."""
        if checked and self.zoomBtn.isChecked():
            self.zoomBtn.setChecked(False)
        self._mpl_toolbar.pan()

    def _on_zoom_toggled(self, checked: bool) -> None:
        """Toggle native Matplotlib rubber-band box zoom mode."""
        if checked and self.panBtn.isChecked():
            self.panBtn.setChecked(False)
        self._mpl_toolbar.zoom()

    def _zoom_at(self, cx: float, cy: float, factor: float) -> None:
        """Scale both axes by ``factor`` around the data point (cx, cy)."""
        if not (math.isfinite(cx) and math.isfinite(cy)):
            self._zoom_center(factor)
            return
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self._apply_limits(
            cx + (x0 - cx) * factor, cx + (x1 - cx) * factor,
            cy + (y0 - cy) * factor, cy + (y1 - cy) * factor,
        )
        self._user_zoomed = True
        self._finish_render()

    def _zoom_center(self, factor: float) -> None:
        """Scale both axes by ``factor`` around the current centre."""
        x0, x1 = self.ax.get_xlim()
        y0, y1 = self.ax.get_ylim()
        self._zoom_at((x0 + x1) / 2.0, (y0 + y1) / 2.0, factor)

    def reset_view(self) -> None:
        """Restore the default symmetric ``±1.15 * r_max`` limits."""
        self._user_zoomed = False
        if self._default_xlim is None or self._default_ylim is None:
            self._finish_render()
            return
        self._apply_limits(
            *self._default_xlim, *self._default_ylim
        )
        self._finish_render()

    def _set_default_limits(self, r_max: float) -> None:
        """Record (and apply) the limits for the freshly drawn content."""
        limit = float(r_max) * 1.15
        self._default_xlim = (-limit, limit)
        self._default_ylim = (-limit, limit)
        if self._user_zoomed:
            self._apply_limits(*self._user_xlim, *self._user_ylim)
        else:
            self._apply_limits(-limit, limit, -limit, limit)

    def _on_scroll(self, event) -> None:
        """Ctrl/Cmd + wheel (or plain wheel in pan/zoom mode) zooms."""
        gui_event = getattr(event, "guiEvent", None)
        modifiers = (
            gui_event.modifiers()
            if gui_event is not None and hasattr(gui_event, "modifiers")
            else Qt.KeyboardModifier.NoModifier
        )
        ctrl = bool(modifiers & Qt.KeyboardModifier.ControlModifier)
        nav_active = (
            self.panBtn.isChecked() or self.zoomBtn.isChecked()
        )
        if not ctrl and not nav_active:
            # Plain wheel in neutral mode keeps scrolling the ancestor
            # QScrollArea untouched.
            return
        # Wheel-up zooms IN (narrower span -> factor < 1), wheel-down
        # zooms OUT (wider span -> factor > 1).
        factor = 1.0 / _ZOOM_STEP if event.button == "up" else _ZOOM_STEP
        x, y = event.xdata, event.ydata
        if x is None or y is None:
            self._zoom_center(factor)
        else:
            self._zoom_at(x, y, factor)

    def _on_button_press(self, event) -> None:
        if getattr(event, "dblclick", False):
            self.reset_view()

    def eventFilter(self, obj: QObject, event: QEvent) -> bool:
        """Hand plain wheel events to the enclosing scroll area.

        Neutral mode (no Ctrl/Cmd modifier, pan and box-zoom both off)
        forwards the wheel to the ancestor ``QScrollArea`` and bypasses
        ``FigureCanvasQT.wheelEvent``; Ctrl+Wheel and wheel while pan /
        box-zoom is active keep driving ``_on_scroll`` via Matplotlib.
        """
        if (
            obj is self.canvas
            and event.type() == QEvent.Type.Wheel
            and isinstance(event, QWheelEvent)
        ):
            ctrl = bool(
                event.modifiers()
                & (
                    Qt.KeyboardModifier.ControlModifier
                    | Qt.KeyboardModifier.MetaModifier
                )
            )
            nav_active = (
                self.panBtn.isChecked() or self.zoomBtn.isChecked()
            )
            if (
                not ctrl
                and not nav_active
                and forward_wheel_to_scroll_area(self.canvas, event)
            ):
                event.accept()
                return True  # bypass FigureCanvasQT.wheelEvent
        return super().eventFilter(obj, event)

    def _on_motion(self, event) -> None:
        """Live cursor coordinate readout in the active display unit."""
        x, y = event.xdata, event.ydata
        if (
            event.inaxes is not self.ax
            or x is None
            or y is None
            or not (math.isfinite(x) and math.isfinite(y))
        ):
            self.coordLabel.setText("x = --, y = --")
            return
        # Fixed decimals per unit (never ``.4g`` scientific notation or
        # variable-width jumps) with a fixed sign slot so the
        # monospaced readout has a constant width per magnitude.
        decimals = 2 if self._active_unit == "µm" else 3
        half = 0.5 * 10.0 ** (-decimals)
        if abs(x) < half:
            x = 0.0  # values that round to zero never show "-0.000"
        if abs(y) < half:
            y = 0.0
        suffix = f" {self._active_unit}" if self._active_unit else ""
        self.coordLabel.setText(
            f"x={x: .{decimals}f}, y={y: .{decimals}f}{suffix}"
        )

    def set_static_geometry(
        self,
        title: str,
        r_outer: float,
        r_bore: float,
        r_env: float,
        r_core: float,
        ring_outer: Sequence[float],
        ring_bore: Sequence[float],
        n_cap: int,
        guide_radius: float | None = None,
        unit: str = "",
        r_cane: float | None = None,
    ) -> None:
        """Render a static (non-scrubbed) cross-section.

        All radii are expressed in the display ``unit`` (e.g. ``"mm"``
        or ``"µm"``) and the axes carry a clean tick / label scale in
        that same unit.  Used by the Cane & Stack tab for the
        pre-simulation cane (stage E) and target fiber (stage I)
        schematics: the slider row is hidden, ``guide_radius`` (default:
        core + ring-1 outer radius, i.e. capillaries tangent to the
        core) is the ring-1 center circle radius, and the render is
        memoized on the rounded geometry tuple (including ``unit``) so
        unchanged re-renders cost nothing.  ``r_cane`` is the cane outer
        radius ``OD_c / 2``: when it exceeds the jacket bore the OD_c
        boundary is drawn in warning red above the cyan jacket annulus
        so the physical collision is unmistakable.
        """

        def rk(value: float) -> float | None:
            v = float(value)
            return round(v, 9) if math.isfinite(v) else None

        key = (
            "static", title, rk(r_outer), rk(r_bore), rk(r_env),
            rk(r_core), tuple(rk(v) for v in ring_outer),
            tuple(rk(v) for v in ring_bore), int(n_cap),
            rk(guide_radius) if guide_radius is not None else None,
            unit, rk(r_cane) if r_cane is not None else None,
        )
        if unit != self._last_unit:
            # A display-unit change invalidates any user zoom.
            self._apply_user_reset()
            self._last_unit = unit
        if key == self._last_state_key:
            return
        self._last_state_key = key

        r_outer = float(r_outer)
        r_bore = float(r_bore)
        r_env = float(r_env)
        r_core = float(r_core)
        r_cane_val = (
            float(r_cane)
            if r_cane is not None and math.isfinite(float(r_cane))
            else None
        )
        rings_o = [float(v) for v in ring_outer]
        rings_i = [float(v) for v in ring_bore]
        finite = (
            math.isfinite(r_outer) and math.isfinite(r_bore)
            and math.isfinite(r_env) and math.isfinite(r_core)
            and all(math.isfinite(v) for v in rings_o + rings_i)
        )
        self.slider_row.hide()
        self.zmSlider.setEnabled(False)
        self.z_label.setText("z = -- mm")
        if not finite or not r_outer > 0.0:
            self._draw_invalid(title)
            return

        self._clear_axes()
        # Jacket annulus (or bare outline when the bore is degenerate).
        if 0.0 < r_bore < r_outer:
            self.ax.add_patch(
                Wedge(
                    (0.0, 0.0), r_outer, 0.0, 360.0,
                    width=max(r_outer - r_bore, 1e-9),
                    facecolor=CYAN_DARK, edgecolor=CYAN, lw=1.8,
                )
            )
        else:
            self.ax.add_patch(
                Circle(
                    (0.0, 0.0), r_outer, facecolor="none",
                    edgecolor=CYAN, lw=1.8,
                )
            )
        # Dashed consolidation-front envelope inside the bore.
        if 0.0 < r_env < r_bore:
            self.ax.add_patch(
                Circle(
                    (0.0, 0.0), r_env, facecolor="none",
                    edgecolor=TEXT_MUTED, lw=1.0, linestyle="--",
                )
            )
        # Central core rod / hole.
        if r_core > 0.0:
            self.ax.add_patch(
                Circle(
                    (0.0, 0.0), r_core, facecolor=SURFACE_LOWEST,
                    edgecolor=CYAN_DARK, lw=0.8,
                )
            )

        # Ring 1 centers: tangent to the core unless overridden.
        guide = guide_radius
        if guide is None:
            guide = r_core + rings_o[0] if rings_o else r_core
        if not math.isfinite(guide):
            guide = r_core
        host = guide + (rings_o[0] if rings_o else 0.0)
        ring_centers = compute_capillary_centers(
            host, rings_o, rings_i, int(n_cap),
        )
        self._draw_capillary_rings(rings_o, rings_i, ring_centers)

        # Cane outer boundary OD_c, drawn ABOVE the cyan jacket annulus
        # (zorder 5/6) so any physical overlap is unmistakably visible.
        if r_cane_val is not None and r_cane_val > 0.0:
            collision = r_cane_val > r_bore  # OD_c > ID_j
            color = _DANGER if collision else _MUTED_GREY
            if r_cane_val > r_env:
                self.ax.add_patch(
                    Wedge(
                        (0.0, 0.0), r_cane_val, 0.0, 360.0,
                        width=max(r_cane_val - r_env, 1e-9),
                        facecolor=color, edgecolor="none", alpha=0.10,
                        zorder=5,
                    )
                )
            self.ax.add_patch(
                Circle(
                    (0.0, 0.0), r_cane_val, facecolor="none",
                    edgecolor=color, lw=1.8, linestyle="--", zorder=6,
                )
            )

        r_max = max(r_outer, r_core)
        if r_cane_val is not None:
            r_max = max(r_max, r_cane_val)
        self._set_default_limits(r_max)
        self.ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        self._style_axes(unit)
        self._finish_render()

    def _draw_invalid(self, title: str) -> None:
        """Non-finite / degenerate geometry fallback view."""
        self._clear_axes()
        self.ax.text(
            0.5, 0.5, "invalid geometry", ha="center", va="center",
            transform=self.ax.transAxes, fontsize=10, color=TEXT_MUTED,
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self.ax.set_title(title, fontsize=10.5, fontweight="bold", pad=8)
        self._style_axes()
        self._set_default_limits(1.0)
        self._finish_render()

    # -- slots --------------------------------------------------------------
    def _on_slider(self, value: int) -> None:
        if self._result is None or len(self._result.z) < 2:
            return
        n = len(self._result.z)
        self._index = min(int(value * (n - 1) / _SLIDER_STEPS), n - 1)
        self._refresh()

    # -- drawing ------------------------------------------------------------
    def _draw_empty(self) -> None:
        if self._last_state_key == ("empty",):
            self._finish_render()
            return
        self._last_state_key = ("empty",)
        self._clear_axes()
        self.ax.text(
            0.5, 0.5, "Run a computation to scrub the cross-section",
            ha="center", va="center", transform=self.ax.transAxes,
            fontsize=10, color=TEXT_MUTED,
        )
        self.ax.set_xticks([])
        self.ax.set_yticks([])
        self._style_axes()
        self._set_default_limits(1.0)
        self._finish_render()

    def _style_axes(self, unit: str = "") -> None:
        """Theme the axes; a non-empty ``unit`` adds a clean scale.

        With ``unit`` (e.g. ``"mm"`` / ``"µm"``) the axes show sparse
        ``MaxNLocator`` ticks with unit-bearing labels and a subtle
        dotted grid so diameters / gaps can be read off the schematic;
        without it only the plain ``x`` / ``y`` labels remain.
        """
        self.figure.patch.set_facecolor(BG_DARK)
        self.ax.set_facecolor(SURFACE_LOWEST)
        self.ax.title.set_color(TEXT_MUTED)
        self._active_unit = unit
        for spine in self.ax.spines.values():
            spine.set_color("#3a494a")
        self.ax.set_xlabel(
            f"x [{unit}]" if unit else "x",
            fontsize=8.5, color=TEXT_MUTED, labelpad=3,
        )
        self.ax.set_ylabel(
            f"y [{unit}]" if unit else "y",
            fontsize=8.5, color=TEXT_MUTED, labelpad=3,
        )
        if not unit:
            return
        self.ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
        self.ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        self.ax.tick_params(
            axis="both", which="both", labelsize=8.5, length=3.5,
            colors=TEXT_MUTED,
        )
        self.ax.grid(True, linestyle=":", alpha=0.35, color="#3a494a")

    def _draw_capillary_rings(
        self,
        rings_o: list[float],
        rings_i: list[float],
        ring_centers: list[list[tuple[float, float]]],
    ) -> None:
        """Neon capillary rings (one tube per azimuth per ring).

        Each capillary wall is a true data-coordinate annulus (a
        :class:`~matplotlib.patches.Wedge` of ``width = r_outer -
        r_bore``), so doubling the wall thickness ``t_i`` doubles the
        rendered geometric width.  The interior bore is painted back to
        the clean dark background *before* any nested ring is drawn on
        top of it (rings render outer-to-inner).
        """
        for i, centers_i in enumerate(ring_centers):
            neon = RING_FACE_COLORS[i % len(RING_FACE_COLORS)]
            rc_o = rings_o[i]
            rc_i = rings_i[i]
            wall_t = max(rc_o - rc_i, 0.0)
            for cx, cy in centers_i:
                # Clean dark bore underneath (nested rings draw later,
                # i.e. above this fill).
                self.ax.add_patch(
                    Circle(
                        (cx, cy), rc_i, facecolor=SURFACE_LOWEST,
                        edgecolor="none",
                    )
                )
                if wall_t > 0.0:
                    self.ax.add_patch(
                        Wedge(
                            (cx, cy), rc_o, 0.0, 360.0, width=wall_t,
                            facecolor=neon, edgecolor=neon,
                            linewidth=0.2, antialiased=True,
                        )
                    )
                else:
                    self.ax.add_patch(
                        Circle(
                            (cx, cy), rc_o, facecolor="none",
                            edgecolor=neon, lw=0.9,
                        )
                    )

    def _draw_elliptical_capillary_rings(
        self,
        r_bore: float,
        rings_o: list[float],
        rings_i: list[float],
        ellipticities: list[float],
        n_cap: int,
    ) -> int:
        """Draw radially squashed ovoid capillary rings (tangent to parent)."""
        n_rings = min(len(rings_o), len(rings_i), len(ellipticities))
        rho = float(r_bore)
        host_b = float(r_bore)
        drawn = 0
        for i in range(n_rings):
            rc_o = float(rings_o[i])
            rc_i = float(rings_i[i])
            e_i = max(float(ellipticities[i]), 1.0)
            if not (math.isfinite(rc_o) and math.isfinite(rc_i) and math.isfinite(e_i)):
                break
            if rc_o <= 0.0 or rc_i <= 0.0:
                break
            a_in, b_in, t_ell, a_out, b_out = elliptical_wall_and_axes(
                rc_o, rc_i, e_i
            )
            if b_out > host_b:
                break
            rho = (
                (float(r_bore) - b_out)
                if i == 0
                else (rho + host_b - b_out)
            )
            if not math.isfinite(rho) or rho < 0.0:
                break
            neon = RING_FACE_COLORS[i % len(RING_FACE_COLORS)]
            for k in range(int(n_cap)):
                theta = 2.0 * math.pi * k / int(n_cap)
                deg = math.degrees(theta)
                cx = rho * math.cos(theta)
                cy = rho * math.sin(theta)
                # Outer filled ellipse in neon, then inner bore in dark fill.
                if t_ell > 0.0:
                    self.ax.add_patch(
                        Ellipse(
                            (cx, cy),
                            width=2.0 * b_out,
                            height=2.0 * a_out,
                            angle=deg,
                            facecolor=neon,
                            edgecolor=neon,
                            linewidth=0.2,
                            antialiased=True,
                        )
                    )
                    self.ax.add_patch(
                        Ellipse(
                            (cx, cy),
                            width=2.0 * b_in,
                            height=2.0 * a_in,
                            angle=deg,
                            facecolor=SURFACE_LOWEST,
                            edgecolor="none",
                        )
                    )
                else:
                    self.ax.add_patch(
                        Ellipse(
                            (cx, cy),
                            width=2.0 * b_out,
                            height=2.0 * a_out,
                            angle=deg,
                            facecolor="none",
                            edgecolor=neon,
                            lw=0.9,
                        )
                    )
            host_b = b_in
            drawn += 1
        return drawn

    def _refresh(self) -> None:
        result = self._result
        if result is None:
            self._draw_empty()
            return
        # Memoized render signature: unchanged (result, index) -> no-op.
        key = (id(self._result_ref), self._index, self._result_unit)
        if key == self._last_state_key:
            self._finish_render()
            return
        self._last_state_key = key
        idx = self._index
        z_mm = float(result.z[idx]) * 1e3
        self.z_label.setText(f"z = {z_mm:.2f} mm")
        self._clear_axes()

        scale = 1e3 if self._result_unit == "mm" else 1e6
        R = float(result.R[idx]) * scale
        r = float(result.r[idx]) * scale
        rings_o = [float(a[idx]) * scale for a in result.Rc]
        rings_i = [float(a[idx]) * scale for a in result.rc]
        n_cap = int(result.inputs.n_capillaries)

        # Jacket annulus: neon cyan ring between r and R.
        self.ax.add_patch(
            Wedge(
                (0.0, 0.0), R, 0.0, 360.0, width=max(R - r, 1e-9),
                facecolor=CYAN_DARK, edgecolor=CYAN, lw=1.8,
            )
        )
        # Core hole (dark).
        self.ax.add_patch(
            Circle(
                (0.0, 0.0), r, facecolor=SURFACE_LOWEST,
                edgecolor=CYAN_DARK, lw=0.8,
            )
        )

        # Nested rings: draw true ovoids when 3D ellipticity > 1, else circles.
        ells = (
            [float(a[idx]) for a in result.ellipticity_z]
            if len(result.ellipticity_z) == len(rings_o) and len(rings_o) > 0
            else []
        )
        if ells and max(ells) > 1.0005:
            n_drawn = self._draw_elliptical_capillary_rings(
                r, rings_o, rings_i, ells, n_cap
            )
        else:
            ring_centers = compute_capillary_centers(r, rings_o, rings_i, n_cap)
            self._draw_capillary_rings(rings_o, rings_i, ring_centers)
            n_drawn = len(ring_centers)

        self._set_default_limits(max(R, r))
        self.ax.set_title(
            f"Cross-section at z = {z_mm:.2f} mm "
            f"({n_cap} capillaries, {n_drawn} nested ring(s))",
            fontsize=10.5,
            fontweight="bold",
            pad=8,
        )
        # The scrubbed view renders radii in the configured display unit.
        self._style_axes(self._result_unit)
        self._finish_render()
