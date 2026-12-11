"""Headless offscreen Qt GUI tests for the SEM / microscope inspector.

Run with:
``QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui_sem_inspector.py``.
"""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage
from PySide6.QtWidgets import QDialog, QFileDialog
from scipy.special import erf

from app.dialogs.sem_inspector import SemApplyPayload, SemInspectorDialog
from app.widgets.validators import read_double
from src.sem_metrology import ScaleCalibration, load_microscope_rgb
from tests.conftest import cleanup_widget

_SEM_N = 1024
_SEM_CENTER = 512.0
_SEM_BANNER_START = 905
_SEM_EDGE_SIGMA = 0.6


def _sem_inside(r: np.ndarray, r0: float) -> np.ndarray:
    """Smooth (erf) indicator of ``r < r0``."""
    s = _SEM_EDGE_SIGMA * math.sqrt(2.0)
    return 0.5 * (1.0 - erf((r - r0) / s))


def _sem_two_ring_image() -> np.ndarray:
    """Synthetic bright-silica 2-ring cane micrograph with banner."""
    rings = ((215.0, 85.0, 105.0), (245.0, 45.0, 55.0))
    n_cap, r_zeta, od = 6, 320.0, 365.0
    xx, yy = np.meshgrid(
        np.arange(_SEM_N, dtype=float), np.arange(_SEM_N, dtype=float)
    )
    r = np.hypot(xx - _SEM_CENTER, yy - _SEM_CENTER)
    comps = [_sem_inside(r, od) - _sem_inside(r, r_zeta)]
    rho1, _rc1, rcap1 = rings[0]
    comps.append(_sem_inside(r, rho1 - rcap1))
    for k in range(n_cap):
        th = k * 2.0 * math.pi / n_cap
        for rho, rc, rcap in rings:
            d = np.hypot(
                xx - (_SEM_CENTER + rho * math.cos(th)),
                yy - (_SEM_CENTER + rho * math.sin(th)),
            )
            comps.append(_sem_inside(d, rcap) - _sem_inside(d, rc))
    silica = np.ones((_SEM_N, _SEM_N))
    for comp in comps:
        silica *= 1.0 - comp
    silica = 1.0 - silica
    rng = np.random.default_rng(42)
    img = np.clip(silica + rng.normal(0.0, 0.04, (_SEM_N, _SEM_N)), 0.0, 1.0)
    img[_SEM_BANNER_START:, :] = np.clip(
        0.90 + rng.normal(0.0, 0.04, (_SEM_N - _SEM_BANNER_START, _SEM_N)),
        0.0,
        1.0,
    )
    return img


def _mpl_event(x, y, button=1, dblclick=False):
    """Minimal matplotlib button event for inspector-canvas simulation."""
    return SimpleNamespace(xdata=x, ydata=y, button=button, dblclick=dblclick)


def test_scaling_tab_sem_import_buttons(
    qapp, monkeypatch, make_window
) -> None:
    """The cane image import button opens a cane-image file dialog.

    The fiber SEM import button was removed with the unit/preset
    simplification: only the cane button remains.
    """
    win = make_window()
    s = win.scaling_tab
    before = s.odcEdit.text()
    captured: dict[str, str] = {}

    def _fake_dialog(*args, **kwargs):
        captured["filter"] = (
            args[-1] if args else str(kwargs.get("filter", ""))
        )
        return ("", "")

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(_fake_dialog),
    )
    assert hasattr(s, "importCaneSemButton")
    assert not hasattr(s, "importFiberSemButton")
    assert s.importCaneSemButton.text() == "Import Cane Image"
    s.importCaneSemButton.click()
    assert not s.statusLabel.text().startswith("Scaling error")
    assert s.odcEdit.text() == before
    filt = captured["filter"]
    for ext in ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff"):
        assert ext in filt, ext
    assert "All files (*)" in filt


def test_sem_inspector_export_summary_and_apply_all(
    qapp, make_window
) -> None:
    """The export summary shows every value and Apply exports them all."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img,
        calibration=ScaleCalibration(2e-6),
        stage="cane",
        nested=2,
        n_cap=6,
        known_od_mm=3.8,
    )
    try:
        dlg.redetectButton.click()
        assert dlg.knownOdEdit.text() == "3.8"  # prefilled from the tab
        assert "Apply to Cane Tab" in dlg.applyButton.text()
        summary = dlg.exportSummaryLabel.text()
        for token in (
            "OD_c", "ID_c", "D_core_c", "n_cap", "nested", "cap1", "cap2",
        ):
            assert token in summary, summary
        p = dlg.payload()
        assert p.od == pytest.approx(730.0 * 2e-6, rel=0.02)
        # D_core_c = ID_c - 2 * (d_1 + 2 * t_1) from circular estimate.
        est = dlg._estimate
        id_c = est.zeta_px * 2e-6
        d1 = est.ring_bore_px[0] * 2e-6
        t1 = est.ring_wall_px[0] * 2e-6
        assert p.d_core == pytest.approx(
            id_c - 2.0 * (d1 + 2.0 * t1), rel=0.02
        )
        assert p.d_core == pytest.approx(220.0 * 2e-6, rel=0.05)
        assert p.n_cap == 6  # inherited from the Cane & Stack tab
        assert p.nested == 2
        assert len(p.ring_bore) == 2 and len(p.ring_wall) == 2

        # The single Apply button accepts the dialog.
        dlg.applyButton.click()
        assert dlg.result() == QDialog.DialogCode.Accepted

        # The full payload lands cleanly in the Cane & Stack tab.
        win = make_window()
        s = win.scaling_tab
        s.apply_sem_payload(p)
        assert read_double(s.odcEdit) == pytest.approx(p.od * 1e3, rel=1e-6)
        assert read_double(s.dcorecEdit) == pytest.approx(
            p.d_core * 1e3, rel=1e-6
        )
        assert s.ncapSpinBox.value() == 6
        assert s.nestedSpinBox.value() == 2
        assert read_double(s.dcEdits[0]) == pytest.approx(
            p.ring_bore[0] * 1e3, rel=1e-6
        )
        assert read_double(s.tcEdits[0]) == pytest.approx(
            p.ring_wall[0] * 1e3, rel=1e-6
        )
    finally:
        cleanup_widget(qapp, dlg)


def test_sem_inspector_removed_clutter(qapp) -> None:
    """The streamlined dialog drops the caliper / bar / checkbox UI."""
    dlg = SemInspectorDialog(image=None, stage="cane", nested=2)
    dlg2 = SemInspectorDialog(image=None, stage="cane", known_od_mm=4.2)
    try:
        for name in (
            "toolBar",
            "barLengthEdit",
            "toolCaliper",
            "profileCanvas",
            "ncapHintSpin",
            "nestedSpin",
            "applyOdCheck",
            "applyCoreCheck",
            "applyNcapCheck",
            "applyRingDChecks",
            "applyRingTChecks",
            "wallOnlyButton",
            "selectAllButton",
        ):
            assert not hasattr(dlg, name), name
        targets = [
            dlg.circleTargetCombo.itemText(i)
            for i in range(dlg.circleTargetCombo.count())
        ]
        assert targets == ["OD_c", "ID_c"]
        assert "D_core" not in targets
        assert "Nested rings: 2" in dlg.nestedLabel.text()
        assert "from Cane & Stack" in dlg.nestedLabel.text()
        rings = [
            dlg.polyRingCombo.itemText(i)
            for i in range(dlg.polyRingCombo.count())
        ]
        assert rings == ["cap1", "cap2"]
        # known_od_mm prefill (invalid values fall back to the default).
        assert dlg2.knownOdEdit.text() == "4.2"
    finally:
        cleanup_widget(qapp, dlg2)
        cleanup_widget(qapp, dlg)


def test_scaling_tab_apply_sem_payload_selective(qapp, make_window) -> None:
    """A wall-only payload touches only the matching thickness edits."""
    win = make_window()
    s = win.scaling_tab
    s.odcEdit.setText("3.8")
    s.dcorecEdit.setText("1.4")
    for i, (d, t) in enumerate(
        ((0.085, 0.005), (0.22, 0.006), (0.16, 0.007))
    ):
        s.dcEdits[i].setText(f"{d}")
        s.tcEdits[i].setText(f"{t}")
    s.apply_sem_payload(
        SemApplyPayload(stage="cane", ring_wall=(40e-6, 20e-6), nested=2)
    )
    assert read_double(s.tcEdits[0]) == pytest.approx(0.04, rel=1e-6)
    assert read_double(s.tcEdits[1]) == pytest.approx(0.02, rel=1e-6)
    assert read_double(s.tcEdits[2]) == pytest.approx(0.007, rel=1e-9)
    assert read_double(s.odcEdit) == pytest.approx(3.8, rel=1e-9)
    assert read_double(s.dcorecEdit) == pytest.approx(1.4, rel=1e-9)
    assert read_double(s.dcEdits[0]) == pytest.approx(0.085, rel=1e-9)
    assert read_double(s.dcEdits[1]) == pytest.approx(0.22, rel=1e-9)

    # Target fiber edits are fixed in µm.
    s.dfEdit.setText("125")
    s.dcorefEdit.setText("35")
    for edit, value in zip(s.dfEdits, ("0.3", "0.2", "0.15"), strict=True):
        edit.setText(value)
    for edit, value in zip(s.tfEdits, ("0.3", "0.2", "0.15"), strict=True):
        edit.setText(value)
    s.apply_sem_payload(
        SemApplyPayload(
            stage="fiber", od=124.8e-6, ring_wall=(4e-6, 2e-6), nested=2
        )
    )
    assert read_double(s.tfEdits[0]) == pytest.approx(4.0, rel=1e-6)
    assert read_double(s.tfEdits[1]) == pytest.approx(2.0, rel=1e-6)
    assert read_double(s.tfEdits[2]) == pytest.approx(0.15, rel=1e-9)
    assert read_double(s.dfEdit) == pytest.approx(124.8, rel=1e-6)


def test_scaling_tab_import_cane_image_loads_rgb(
    qapp, monkeypatch, tmp_path, make_window
) -> None:
    """_on_import_sem loads grayscale + RGB and passes rgb to the dialog."""
    img = _sem_two_ring_image()
    png = tmp_path / "cane.png"
    h, w = img.shape
    qimg = QImage(
        (img * 255.0).astype(np.uint8).tobytes(),
        w,
        h,
        w,
        QImage.Format.Format_Grayscale8,
    )
    assert qimg.save(str(png))
    win = make_window()
    s = win.scaling_tab
    seen: dict = {}

    class _FakeDialog:
        def __init__(
            self, image=None, calibration=None, stage="cane",
            *, rgb=None, nested=1, n_cap=None, known_od_mm=None,
            parent=None,
        ):
            seen["image"] = image
            seen["rgb"] = rgb
            seen["stage"] = stage
            seen["nested"] = nested
            seen["n_cap"] = n_cap
            seen["known_od_mm"] = known_od_mm

        def exec(self):
            return QDialog.DialogCode.Accepted

        def payload(self):
            return SemApplyPayload(stage="cane", od=1.2e-3)

    monkeypatch.setattr(
        QFileDialog,
        "getOpenFileName",
        staticmethod(lambda *a, **k: (str(png), "")),
    )
    monkeypatch.setattr(
        "app.dialogs.sem_inspector.SemInspectorDialog", _FakeDialog
    )
    s.nestedSpinBox.setValue(2)
    s.ncapSpinBox.setValue(7)
    s.odcEdit.setText("3.9")
    s.importCaneSemButton.click()
    assert seen["stage"] == "cane"
    assert seen["image"] is not None and seen["image"].ndim == 2
    assert seen["rgb"] is not None and seen["rgb"].ndim == 3
    # Inherited state flows from the Cane & Stack tab.
    assert seen["nested"] == 2
    assert seen["n_cap"] == 7
    assert seen["known_od_mm"] == pytest.approx(3.9)
    assert read_double(s.odcEdit) == pytest.approx(1.2, rel=1e-9)


def test_sem_inspector_known_od_calibration(qapp) -> None:
    """Known-OD_c calibration derives the pixel size from the OD circle."""
    dlg = SemInspectorDialog(image=_sem_two_ring_image(), stage="cane")
    try:
        assert not dlg._pixel_size_m
        dlg.knownOdEdit.setText("3.8")
        dlg.knownOdApplyButton.click()
        # Synthetic cane: OD radius 365 px -> diameter 730 px.
        assert dlg._pixel_size_m == pytest.approx(3.8e-3 / 730.0, rel=0.02)
    finally:
        cleanup_widget(qapp, dlg)


def test_sem_inspector_circle_targets_and_drag(qapp) -> None:
    """3-point circles and rim drags update OD_c / ID_c."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img, calibration=ScaleCalibration(2e-6), stage="cane",
    )
    try:
        pxm = 2e-6
        # A known OD_c would re-calibrate on every OD_c circle edit; the
        # fixed TIFF calibration stays active while it is disabled.
        dlg.knownOdEdit.setText("0")
        targets = [
            dlg.circleTargetCombo.itemText(i)
            for i in range(dlg.circleTargetCombo.count())
        ]
        assert targets == ["OD_c", "ID_c"]
        # OD_c: a 3-point circumcircle at radius 300 px around the centre.
        dlg.circleTargetCombo.setCurrentText("OD_c")
        dlg.toolCircle.click()
        for th in (0.0, 2.1, 4.2):
            dlg._on_press(_mpl_event(
                512.0 + 300.0 * math.cos(th), 512.0 + 300.0 * math.sin(th)
            ))
        p_od = dlg.payload()
        assert p_od.od == pytest.approx(600.0 * pxm, rel=1e-3)

        # ID_c: a 3-point circumcircle at radius 250 px updates D_core_c
        # (= ID_c - 2 * (d_1 + 2 * t_1)) by twice the radial change, and
        # refreshes exportSummaryLabel live.
        p_before = dlg.payload()
        summary_before = dlg.exportSummaryLabel.text()
        assert p_before.d_core is not None
        ze0 = next(c for c in dlg._effective_circles() if c.kind == "zeta")
        dlg.circleTargetCombo.setCurrentText("ID_c")
        dlg.toolCircle.click()
        for th in (0.5, 2.6, 4.7):
            dlg._on_press(_mpl_event(
                512.0 + 250.0 * math.cos(th), 512.0 + 250.0 * math.sin(th)
            ))
        ze = next(c for c in dlg._effective_circles() if c.kind == "zeta")
        assert ze.r == pytest.approx(250.0, rel=1e-3)
        p_id = dlg.payload()
        assert p_id.d_core == pytest.approx(
            p_before.d_core - 2.0 * (ze0.r - 250.0) * pxm, rel=1e-3
        )
        assert dlg.exportSummaryLabel.text() != summary_before

        # Edit / Add / Delete cannot select or drag the cane circles:
        # clicking or dragging on the ID_c rim / interior leaves both
        # OD_c and ID_c completely unchanged.
        circles_before = [
            (c.kind, c.xc, c.yc, c.r) for c in dlg._effective_circles()
        ]
        dlg.toolDrag.click()
        dlg._on_press(_mpl_event(ze.xc + ze.r, ze.yc))
        dlg._on_motion(_mpl_event(ze.xc + ze.r + 40.0, ze.yc))
        dlg._on_release(_mpl_event(0.0, 0.0))
        dlg._on_press(_mpl_event(ze.xc + 10.0, ze.yc + 10.0))
        dlg._on_motion(_mpl_event(ze.xc - 30.0, ze.yc - 20.0))
        dlg._on_release(_mpl_event(0.0, 0.0))
        assert [
            (c.kind, c.xc, c.yc, c.r) for c in dlg._effective_circles()
        ] == circles_before
        p_locked = dlg.payload()
        assert p_locked.od == pytest.approx(600.0 * pxm, rel=1e-3)
        assert p_locked.d_core == pytest.approx(p_id.d_core, rel=1e-9)
    finally:
        cleanup_widget(qapp, dlg)


def test_sem_inspector_ctrl_z_undo(qapp) -> None:
    """Ctrl+Z steps back across polygon clicks, finished polygons,
    vertex drag / insert / delete, Delete Cap, Clear Ring, Circle
    (3 pt) and Auto Select while preserving xlim / ylim."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img, calibration=ScaleCalibration(2e-6), stage="cane",
        nested=1,
    )
    try:
        dlg.knownOdEdit.setText("0")
        cx, cy = 512.0 + 215.0, 512.0
        dlg._ax.set_xlim(cx - 150.0, cx + 150.0)
        dlg._ax.set_ylim(cy + 150.0, cy - 150.0)
        xlim = dlg._ax.get_xlim()
        ylim = dlg._ax.get_ylim()

        # Every trace click and the finish push an undo snapshot.
        dlg.polyRingCombo.setCurrentText("cap1")
        dlg.traceInnerButton.click()
        for k in range(4):
            th = 0.5 + k * math.pi / 2
            dlg._on_press(_mpl_event(
                cx + 85.0 * math.cos(th), cy + 85.0 * math.sin(th)
            ))
        assert len(dlg._poly_clicks) == 4
        assert len(dlg._undo_stack) == 4
        dlg.finishPolyButton.click()
        assert len(dlg._polygons) == 1
        assert len(dlg._undo_stack) == 5

        # A vertex click without motion pushes nothing; a real drag
        # pushes exactly one snapshot on release.
        v0 = dlg._polygons[0].vertices[0].copy()
        dlg.toolDrag.click()
        dlg._on_press(_mpl_event(v0[0], v0[1]))
        dlg._on_release(_mpl_event(0.0, 0.0))
        assert len(dlg._undo_stack) == 5
        dlg._on_press(_mpl_event(v0[0], v0[1]))
        dlg._on_motion(_mpl_event(v0[0] + 25.0, v0[1] - 10.0))
        dlg._on_release(_mpl_event(0.0, 0.0))
        assert dlg._polygons[0].vertices[0][0] == pytest.approx(v0[0] + 25.0)
        assert len(dlg._undo_stack) == 6

        # An edge click inserts a vertex (its immediate drag shares the
        # insert snapshot); the Delete key removes a vertex again.
        v0b = dlg._polygons[0].vertices[0].copy()
        v1 = dlg._polygons[0].vertices[1].copy()
        mid = (v0b + v1) / 2.0
        offset_data = 4.0 / dlg._px_per_data()
        dlg._on_press(_mpl_event(mid[0] + offset_data, mid[1]))
        dlg._on_motion(_mpl_event(mid[0] + 5.0, mid[1] + 5.0))
        dlg._on_release(_mpl_event(0.0, 0.0))
        assert dlg._polygons[0].vertices.shape[0] == 5
        assert len(dlg._undo_stack) == 7
        vsel = dlg._polygons[0].vertices[1].copy()
        dlg._on_press(_mpl_event(vsel[0], vsel[1]))
        dlg._on_release(_mpl_event(0.0, 0.0))
        dlg.keyPressEvent(SimpleNamespace(
            key=lambda: Qt.Key.Key_Delete, accept=lambda: None
        ))
        assert dlg._polygons[0].vertices.shape[0] == 4
        assert len(dlg._undo_stack) == 8

        # Ctrl+Z (via keyPressEvent) undoes the vertex delete ...
        dlg.keyPressEvent(SimpleNamespace(
            key=lambda: Qt.Key.Key_Z,
            modifiers=lambda: Qt.KeyboardModifier.ControlModifier,
            accept=lambda: None,
        ))
        assert dlg._polygons[0].vertices.shape[0] == 5
        # ... then the insert, the drag and the finished polygon.
        dlg.undo()
        assert dlg._polygons[0].vertices.shape[0] == 4
        assert dlg._polygons[0].vertices[0][0] == pytest.approx(v0[0] + 25.0)
        dlg.undo()
        assert dlg._polygons[0].vertices[0][0] == pytest.approx(v0[0])
        dlg.undo()
        assert not dlg._polygons
        assert len(dlg._poly_clicks) == 4
        # ... and finally the clicks themselves, one by one.
        for expected in (3, 2, 1, 0):
            dlg.undo()
            assert len(dlg._poly_clicks) == expected
        assert not dlg._undo_stack

        # Delete Cap and Clear Ring are undoable, too.
        dlg.traceInnerButton.click()
        for k in range(4):
            th = 0.5 + k * math.pi / 2
            dlg._on_press(_mpl_event(
                cx + 85.0 * math.cos(th), cy + 85.0 * math.sin(th)
            ))
        dlg.finishPolyButton.click()
        assert len(dlg._polygons) == 1
        dlg.deletePolyButton.click()
        assert not dlg._polygons
        dlg.undo()
        assert len(dlg._polygons) == 1
        dlg.clearRingButton.click()
        assert not dlg._polygons
        dlg.undo()
        assert len(dlg._polygons) == 1

        # Circle (3 pt): every click and the finished circle undo.
        dlg.circleTargetCombo.setCurrentText("ID_c")
        dlg.toolCircle.click()
        for th in (0.5, 2.6, 4.7):
            dlg._on_press(_mpl_event(
                512.0 + 250.0 * math.cos(th), 512.0 + 250.0 * math.sin(th)
            ))
        ze = next(c for c in dlg._effective_circles() if c.kind == "zeta")
        assert ze.r == pytest.approx(250.0, rel=1e-3)
        dlg.undo()
        ze = next(c for c in dlg._effective_circles() if c.kind == "zeta")
        assert ze.r == pytest.approx(320.0, rel=0.02)
        for _ in range(3):
            dlg.undo()
        assert not dlg._clicks
        # Zoom is preserved across every undo.
        assert dlg._ax.get_xlim() == xlim
        assert dlg._ax.get_ylim() == ylim
    finally:
        cleanup_widget(qapp, dlg)

    # Auto Select is undoable back to the pre-analysis state.
    ref = Path(__file__).resolve().parents[1] / "reference" / "cane_image.png"
    if not ref.is_file():
        pytest.skip("reference/cane_image.png not available")
    rgb = load_microscope_rgb(ref)
    dlg2 = SemInspectorDialog(image=None, rgb=rgb, stage="cane")
    try:
        info_before = dlg2.infoLabel.text()
        assert dlg2._estimate is None
        dlg2.autoSelectButton.click()
        assert dlg2._polygons
        assert dlg2._estimate is not None
        assert dlg2.infoLabel.text() != info_before
        dlg2._ax.set_xlim(100.0, 400.0)
        dlg2._ax.set_ylim(500.0, 200.0)
        xlim2 = dlg2._ax.get_xlim()
        ylim2 = dlg2._ax.get_ylim()
        dlg2.keyPressEvent(SimpleNamespace(
            key=lambda: Qt.Key.Key_Z,
            modifiers=lambda: Qt.KeyboardModifier.ControlModifier,
            accept=lambda: None,
        ))
        assert dlg2._estimate is None
        assert not dlg2._polygons
        assert not dlg2._undo_stack
        assert dlg2.infoLabel.text() == info_before
        assert dlg2._ax.get_xlim() == xlim2
        assert dlg2._ax.get_ylim() == ylim2
    finally:
        cleanup_widget(qapp, dlg2)


def test_sem_inspector_polygon_draw_drag_delete(qapp) -> None:
    """Multipoint cap1/cap2 polygons drive the payload; vertex drag and
    delete live-update it, and single-tube tracing preserves n_cap."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img, calibration=ScaleCalibration(2e-6), stage="cane",
        nested=2,
    )
    try:
        pxm = 2e-6

        def _trace(ring_text, trace_button, cx, cy, radius):
            dlg.polyRingCombo.setCurrentText(ring_text)
            trace_button.click()
            # Square-spaced vertices -> d_eq = r * sqrt(8 / pi) exactly.
            for k in range(4):
                th = 0.5 + k * math.pi / 2
                dlg._on_press(_mpl_event(
                    cx + radius * math.cos(th), cy + radius * math.sin(th)
                ))
            dlg.finishPolyButton.click()

        # One representative ring-1 tube (rho = 215 px, bore/wall 85/105)
        # and one representative ring-2 tube (rho = 245 px, 45/55).
        _trace("cap1", dlg.traceInnerButton, 512.0 + 215.0, 512.0, 85.0)
        _trace("cap1", dlg.traceOuterButton, 512.0 + 215.0, 512.0, 105.0)
        _trace("cap2", dlg.traceInnerButton, 512.0 + 245.0, 512.0, 45.0)
        _trace("cap2", dlg.traceOuterButton, 512.0 + 245.0, 512.0, 55.0)

        p = dlg.payload()
        # A 4-vertex polygon at radius r has d_eq = r * sqrt(8 / pi).
        d1 = 85.0 * math.sqrt(8.0 / math.pi)
        t1 = 0.5 * (105.0 - 85.0) * math.sqrt(8.0 / math.pi)
        d2 = 45.0 * math.sqrt(8.0 / math.pi)
        assert p.ring_bore[0] == pytest.approx(d1 * pxm, rel=1e-3)
        assert p.ring_wall[0] == pytest.approx(t1 * pxm, rel=1e-3)
        assert p.ring_bore[1] == pytest.approx(d2 * pxm, rel=1e-3)
        assert len(p.ring_bore) == 2 and len(p.ring_wall) == 2
        assert p.nested == 2
        # < 3 traced cap1 pairs -> the detected n_cap is preserved.
        assert p.n_cap is not None
        assert p.n_cap == dlg._estimate.n_cap
        assert p.n_cap > 1

        # Drag one vertex of the ring-1 inner polygon.
        inner = next(
            q for q in dlg._polygons if q.ring == 1 and q.kind == "cap_inner"
        )
        v0 = inner.vertices[0].copy()
        dlg.toolDrag.click()
        dlg._on_press(_mpl_event(v0[0], v0[1]))
        dlg._on_motion(_mpl_event(v0[0] + 25.0, v0[1] - 10.0))
        dlg._on_release(_mpl_event(0.0, 0.0))
        assert inner.vertices[0][0] == pytest.approx(v0[0] + 25.0)
        p2 = dlg.payload()
        assert p2.ring_bore[0] != pytest.approx(p.ring_bore[0], abs=1e-12)

        # Delete the selected (dragged) polygon: ring-1 pair vanishes
        # and ring 1 falls back to circular estimate while cap2 stays.
        dlg.deletePolyButton.click()
        assert all(
            not (q.ring == 1 and q.kind == "cap_inner")
            for q in dlg._polygons
        )
        p3 = dlg.payload()
        assert p3.ring_bore[0] == pytest.approx(170.0 * pxm, rel=0.05)
        assert p3.ring_bore[1] == pytest.approx(d2 * pxm, rel=1e-3)

        # Clear Ring removes remaining cap2 polygons of the active ring.
        dlg.polyRingCombo.setCurrentText("cap2")
        dlg.clearRingButton.click()
        assert not dlg._polygons
    finally:
        cleanup_widget(qapp, dlg)


def test_sem_inspector_zoom_preserved_across_edits(qapp) -> None:
    """xlim/ylim survive tracing, vertex drag / insert / delete and
    circle rim drags; only Reset View re-frames the canvas."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img, calibration=ScaleCalibration(2e-6), stage="cane",
        nested=1,
    )
    try:
        dlg.knownOdEdit.setText("0")
        cx, cy = 512.0 + 215.0, 512.0
        dlg._ax.set_xlim(cx - 150.0, cx + 150.0)
        dlg._ax.set_ylim(cy + 150.0, cy - 150.0)
        xlim = dlg._ax.get_xlim()
        ylim = dlg._ax.get_ylim()

        # Trace a 4-vertex cap1 inner polygon while zoomed in.
        dlg.polyRingCombo.setCurrentText("cap1")
        dlg.traceInnerButton.click()
        for k in range(4):
            th = 0.5 + k * math.pi / 2
            dlg._on_press(_mpl_event(
                cx + 85.0 * math.cos(th), cy + 85.0 * math.sin(th)
            ))
        dlg.finishPolyButton.click()
        assert dlg._ax.get_xlim() == xlim
        assert dlg._ax.get_ylim() == ylim

        # Vertex drag keeps the view.
        v0 = dlg._polygons[0].vertices[0].copy()
        dlg.toolDrag.click()
        dlg._on_press(_mpl_event(v0[0], v0[1]))
        dlg._on_motion(_mpl_event(v0[0] + 25.0, v0[1] - 10.0))
        dlg._on_release(_mpl_event(0.0, 0.0))
        assert dlg._polygons[0].vertices[0][0] == pytest.approx(v0[0] + 25.0)
        assert dlg._ax.get_xlim() == xlim
        assert dlg._ax.get_ylim() == ylim

        # Clicking near an edge (offset by ~4 screen px at high zoom)
        # inserts a vertex there and drags it immediately.
        v0b = dlg._polygons[0].vertices[0].copy()
        v1 = dlg._polygons[0].vertices[1].copy()
        mid = (v0b + v1) / 2.0
        offset_data = 4.0 / dlg._px_per_data()
        dlg._on_press(_mpl_event(mid[0] + offset_data, mid[1]))
        dlg._on_motion(_mpl_event(mid[0] + 5.0, mid[1] + 5.0))
        dlg._on_release(_mpl_event(0.0, 0.0))
        assert dlg._polygons[0].vertices.shape[0] == 5
        assert dlg._ax.get_xlim() == xlim
        assert dlg._ax.get_ylim() == ylim

        # Right-click a vertex to delete it (the polygon keeps >= 3).
        v_del = dlg._polygons[0].vertices[2].copy()
        dlg._on_press(_mpl_event(v_del[0], v_del[1], button=3))
        assert dlg._polygons[0].vertices.shape[0] == 4
        assert dlg._ax.get_xlim() == xlim
        assert dlg._ax.get_ylim() == ylim

        # The Delete key removes the selected vertex as well.
        vsel = dlg._polygons[0].vertices[1].copy()
        dlg._on_press(_mpl_event(vsel[0], vsel[1]))
        dlg._on_release(_mpl_event(0.0, 0.0))
        dlg.keyPressEvent(SimpleNamespace(
            key=lambda: Qt.Key.Key_Delete, accept=lambda: None
        ))
        assert dlg._polygons[0].vertices.shape[0] == 3
        assert dlg._ax.get_xlim() == xlim
        assert dlg._ax.get_ylim() == ylim

        # Circle rim drag keeps the view, too.
        od = next(c for c in dlg._effective_circles() if c.kind == "od")
        dlg._on_press(_mpl_event(od.xc + od.r, od.yc))
        dlg._on_motion(_mpl_event(od.xc + od.r + 20.0, od.yc))
        dlg._on_release(_mpl_event(0.0, 0.0))
        assert dlg._ax.get_xlim() == xlim
        assert dlg._ax.get_ylim() == ylim

        # Reset View restores the full-image extent.
        dlg.resetViewButton.click()
        assert dlg._ax.get_xlim() != xlim
        assert dlg._ax.get_xlim() == pytest.approx((-0.5, 1023.5))
        assert dlg._ax.get_ylim() == pytest.approx((1023.5, -0.5))
    finally:
        cleanup_widget(qapp, dlg)


def test_sem_inspector_double_click_never_closes(qapp) -> None:
    """Rapid double-clicks append vertices; they never close a polygon."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img, calibration=ScaleCalibration(2e-6), stage="cane",
        nested=1,
    )
    try:
        dlg.polyRingCombo.setCurrentText("cap1")
        dlg.traceInnerButton.click()
        cx, cy = 512.0 + 215.0, 512.0
        for k in range(4):
            th = 0.5 + k * math.pi / 2
            dlg._on_press(_mpl_event(
                cx + 85.0 * math.cos(th), cy + 85.0 * math.sin(th)
            ))
        last_th = 0.5 + 1.5 * math.pi
        last = (
            cx + 85.0 * math.cos(last_th), cy + 85.0 * math.sin(last_th)
        )
        # Rapid double-clicks on the last vertex: appended, not closed.
        dlg._on_press(_mpl_event(last[0], last[1], dblclick=True))
        dlg._on_press(_mpl_event(last[0], last[1], dblclick=True))
        assert dlg._poly_clicks
        assert not dlg._polygons
        # Right-click closes the polygon (with the duplicated vertices).
        dlg._on_press(_mpl_event(last[0], last[1], button=3))
        assert not dlg._poly_clicks
        assert len(dlg._polygons) == 1
        assert dlg._polygons[0].vertices.shape[0] == 6
    finally:
        cleanup_widget(qapp, dlg)


def test_sem_inspector_auto_select_reference(qapp) -> None:
    """Auto Select populates editable polygons from a real cane image."""
    ref = Path(__file__).resolve().parents[1] / "reference" / "cane_image.png"
    if not ref.is_file():
        pytest.skip("reference/cane_image.png not available")
    rgb = load_microscope_rgb(ref)
    dlg = SemInspectorDialog(image=None, rgb=rgb, stage="cane")
    try:
        dlg.autoSelectButton.click()
        assert dlg._polygons
        kinds = {c.kind for c in dlg._effective_circles()}
        assert {"od", "zeta"} <= kinds
        # Post-detection vertex adjustment.
        poly = dlg._polygons[0]
        v0 = poly.vertices[0].copy()
        dlg.toolDrag.click()
        dlg._on_press(_mpl_event(v0[0], v0[1]))
        dlg._on_motion(_mpl_event(v0[0] + 4.0, v0[1] + 3.0))
        dlg._on_release(_mpl_event(0.0, 0.0))
        assert poly.vertices[0][0] != v0[0]
        assert poly.vertices[0][1] != v0[1]
    finally:
        cleanup_widget(qapp, dlg)


def test_sem_inspector_outer_polygon_and_od_recalibration_undo(qapp) -> None:
    """Undo restores traceOuterButton state and rolls back OD recalibration."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img,
        calibration=ScaleCalibration(2e-6),
        stage="cane",
        nested=1,
    )
    try:
        dlg.knownOdEdit.setText("3.8")
        cx, cy = 512.0 + 215.0, 512.0
        dlg.polyRingCombo.setCurrentText("cap1")
        dlg.traceOuterButton.click()
        dlg._on_press(_mpl_event(cx + 105.0, cy))
        assert dlg.traceOuterButton.isChecked()
        dlg.traceInnerButton.click()
        assert dlg.traceInnerButton.isChecked()
        dlg.undo()
        assert dlg.traceOuterButton.isChecked()
        assert not dlg.traceInnerButton.isChecked()
        assert dlg._draw_boundary == "cap_outer"

        px_before = dlg._pixel_size_m
        od_before = dlg._effective_diameter_px("od")
        # Clear stack before clicking 3 points so we verify 3 click pushes
        # + 1 _finish_circle push (auto-recalibration adds no 5th step).
        dlg._undo_stack.clear()
        dlg.circleTargetCombo.setCurrentText("OD_c")
        dlg.toolCircle.click()
        for th in (0.0, 2.1, 4.2):
            dlg._on_press(
                _mpl_event(
                    512.0 + 300.0 * math.cos(th),
                    512.0 + 300.0 * math.sin(th),
                )
            )
        assert len(dlg._undo_stack) == 4
        assert dlg._effective_diameter_px("od") == pytest.approx(
            600.0, rel=1e-3
        )
        assert dlg._pixel_size_m != pytest.approx(px_before, rel=1e-3)
        # Single undo rolls back BOTH the installed OD_c circle and pixel size.
        dlg.undo()
        assert len(dlg._undo_stack) == 3
        assert dlg._pixel_size_m == pytest.approx(px_before, rel=1e-9)
        assert dlg._effective_diameter_px("od") == pytest.approx(
            od_before, rel=1e-9
        )
    finally:
        cleanup_widget(qapp, dlg)
