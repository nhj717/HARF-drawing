"""Headless offscreen Qt GUI tests for Cane & Stack scaling and schematics.

Run with ``QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui_scaling.py``.
"""

from __future__ import annotations

import json
import math
import re
from types import SimpleNamespace

import pytest
from matplotlib.colors import to_hex
from matplotlib.patches import Circle, Wedge
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
)

from app.main_window import MainWindow
from app.tabs.tab_scaling import (
    MODE_BACKCALC,
    MODE_FORWARD,
    ScalingTab,
)
from app.widgets.plot_canvas import SCHEMATIC_VIEW
from app.widgets.validators import read_double
from src.models import TargetError, compute_derived_targets
from src.scaling import (
    ScalingError,
    compute_forward_scaling,
    get_scaling_presets,
)
from tests.conftest import cleanup_widget, wheel_event


def test_cross_section_geometry_shape(window: MainWindow, success_result):
    """Ring-1 circles stay inside the jacket bore at every scrub point."""
    d = window.direct_tab
    d.set_result(success_result)
    d.viewCombo.setCurrentText(SCHEMATIC_VIEW)
    xs = d.crossSection
    for value in (0, 250, 500, 750, 1000):
        xs.zmSlider.setValue(value)
        idx = xs.current_index
        r = float(success_result.r[idx])
        rc1 = float(success_result.Rc[0][idx])
        assert rc1 < r
        assert (r - rc1) > 0.0


# ---------------------------------------------------------------------------
# A8: cane & stack scaling tab
# ---------------------------------------------------------------------------


def test_scaling_tab_forward_matches_engine(window: MainWindow) -> None:
    """Preset-0 forward run matches the engine stage-by-stage."""
    preset = get_scaling_presets()[0]
    res = compute_forward_scaling(preset.cane, preset.jacket, preset.factors)
    s = window.scaling_tab
    assert isinstance(s, ScalingTab)
    assert s._result is not None
    for name in ("E", "F", "G", "H", "I"):
        assert s._result.stages[name].zeta == pytest.approx(
            res.stages[name].zeta, rel=1e-9
        )
    id_c_row = next(
        i for i, (_label, attr) in enumerate(ScalingTab.STAGE_ROWS)
        if attr == "zeta"
    )
    assert s.stageTable.item(id_c_row, 0).text() == "ID_c"
    assert "ζ" in s.stageTable.item(id_c_row, 0).toolTip()
    assert float(s.stageTable.item(id_c_row, 1).text()) == pytest.approx(
        res.stages["E"].zeta * 1e3, rel=1e-6
    )
    assert s.allOkBadge.is_ok is True
    assert not s.caneCanvas.slider_row.isVisibleTo(s.caneCanvas)
    assert not s.fiberCanvas.slider_row.isVisibleTo(s.fiberCanvas)


def test_scaling_stage_table_parameter_order_and_nested_rings(
    window: MainWindow,
) -> None:
    """The E->I stage table lists the 15 parameters in the exact order
    (OD_j .. t3) with per-ring d/t rows; absent rings render ``--``."""
    s = window.scaling_tab
    assert isinstance(s, ScalingTab)
    expected_labels = [
        "OD_j", "ID_j", "OD_c", "ID_c", "D_core", "delta (cap gap)",
        "d1", "d1 / D_core", "t1", "d2", "d2 / d1", "t2",
        "d3", "d3 / d2", "t3",
    ]
    assert s.stageTable.rowCount() == 15
    labels = [
        s.stageTable.item(r, 0).text() for r in range(s.stageTable.rowCount())
    ]
    assert labels == expected_labels
    assert [attr for _label, attr in ScalingTab.STAGE_ROWS] == [
        "OD_j", "ID_j", "OD_cane", "zeta", "D_core", "delta",
        "d1", "eta", "t1", "d2", "d2_over_d1", "t2",
        "d3", "d3_over_d2", "t3",
    ]

    def row(attr: str) -> int:
        return next(
            i for i, (_label, a) in enumerate(ScalingTab.STAGE_ROWS)
            if a == attr
        )

    # Startup default is the 1-ring preset: rings 2/3 are absent.
    assert s._result is not None
    assert len(s._result.stages["E"].d) == 1
    for attr in ("d2", "d2_over_d1", "t2", "d3", "d3_over_d2", "t3"):
        for c in range(1, 6):
            assert s.stageTable.item(row(attr), c).text() == "--", attr

    # 3-ring mode: every one of the 15 rows populates for all stages,
    # matching StageGeometry (lengths in mm, ratios dimensionless).
    s.nestedSpinBox.setValue(3)
    assert s._result is not None
    res = s._result
    assert len(res.stages["E"].d) == 3
    for c, stage_name in enumerate(("E", "F", "G", "H", "I"), start=1):
        stage = res.stages[stage_name]
        # Stages E-H render lengths in mm; stage I (fiber) in µm.
        scale = 1e6 if stage_name == "I" else 1e3
        expected = {
            "OD_j": stage.OD_j * scale,
            "ID_j": stage.ID_j * scale,
            "OD_cane": stage.OD_cane * scale,
            "zeta": stage.zeta * scale,
            "D_core": stage.D_core * scale,
            "delta": stage.delta * scale,
            "d1": stage.d[0] * scale,
            "eta": stage.eta,
            "t1": stage.t[0] * scale,
            "d2": stage.d[1] * scale,
            "d2_over_d1": stage.d[1] / stage.d[0],
            "t2": stage.t[1] * scale,
            "d3": stage.d[2] * scale,
            "d3_over_d2": stage.d[2] / stage.d[1],
            "t3": stage.t[2] * scale,
        }
        for attr, value in expected.items():
            text = s.stageTable.item(row(attr), c).text()
            if not math.isfinite(value):
                # Stage "I" (fused fiber) has no jacket bore / cane OD:
                # the engine reports NaN and the table renders "--".
                assert text == "--", (stage_name, attr)
                continue
            assert text != "--", (stage_name, attr)
            assert float(text) == pytest.approx(value, rel=1e-5), (
                stage_name,
                attr,
            )
    # The ID_c row renders zeta in mm for E-H and in µm for stage I.
    for c, stage_name in enumerate(("E", "F", "G", "H", "I"), start=1):
        scale = 1e6 if stage_name == "I" else 1e3
        assert float(s.stageTable.item(row("zeta"), c).text()) == (
            pytest.approx(res.stages[stage_name].zeta * scale, rel=1e-6)
        )


def test_scaling_tab_back_calc_recovers_preset(qapp, make_window) -> None:
    """Back-calc with a fixed jacket recovers the preset-0 cane."""
    win = make_window()
    s = win.scaling_tab
    s.modeCombo.setCurrentText(MODE_BACKCALC)
    assert read_double(s.odcEdit) == pytest.approx(3.8, rel=1e-6)
    assert read_double(s.dcorecEdit) == pytest.approx(1.4, rel=1e-6)
    assert read_double(s.dcEdits[0]) == pytest.approx(0.45, rel=1e-6)
    assert read_double(s.tcEdits[0]) == pytest.approx(0.05, rel=1e-6)
    assert read_double(s.sjEdit) == pytest.approx(40.0, rel=1e-6)
    # Back-calc writes S_j with exactly 2 decimals.
    assert re.fullmatch(r"\d+\.\d{2}", s.sjEdit.text())
    assert s._result is not None
    assert s._result.feasibility.all_ok


def test_scaling_tab_push_pull_round_trip(window: MainWindow) -> None:
    """Push writes the solver tabs; pull+push keeps D0/d0 stable."""
    s = window.scaling_tab
    j = window.jacket_tab
    c = window.capillaries_tab
    o = window.optimization_tab
    s.pushButton.click()
    handoff = s.build_handoff()
    assert read_double(j.D0Edit) == pytest.approx(handoff.D0 * 1e3, rel=1e-9)
    assert read_double(j.d0Edit) == pytest.approx(handoff.d0 * 1e3, rel=1e-9)
    assert c.ncapSpinBox.value() == handoff.n_cap
    assert c.nestedSpinBox.value() == len(handoff.D_c0)
    for i, (dc, dcc) in enumerate(
        zip(handoff.D_c0, handoff.d_c0, strict=True)
    ):
        assert read_double(c.dcEdits[i]) == pytest.approx(
            dc * 1e3, rel=1e-9
        )
        assert read_double(c.dccEdits[i]) == pytest.approx(
            dcc * 1e3, rel=1e-9
        )
    assert read_double(o.tfEdit) == pytest.approx(handoff.tf * 1e6, rel=1e-9)
    assert read_double(o.Dcf1Edit) == pytest.approx(
        handoff.Dcf1 * 1e6, rel=1e-9
    )
    assert read_double(o.DcoreEdit) == pytest.approx(
        handoff.Dcore * 1e6, rel=1e-9
    )
    d0_before = read_double(j.d0Edit)
    s.pullButton.click()
    s.pushButton.click()
    assert read_double(j.D0Edit) == pytest.approx(handoff.D0 * 1e3, rel=1e-6)
    assert read_double(j.d0Edit) == pytest.approx(d0_before, rel=1e-6)


def test_scaling_tab_blocks_invalid_push(window: MainWindow) -> None:
    """An invalid cane edit disables Push and never corrupts the tabs."""
    s = window.scaling_tab
    j = window.jacket_tab
    c = window.capillaries_tab
    o = window.optimization_tab
    assert s.pushButton.isEnabled()
    snap = (
        j.D0Edit.text(), j.d0Edit.text(),
        c.ncapSpinBox.value(), c.nestedSpinBox.value(),
        c.dcEdits[0].text(), c.dccEdits[0].text(),
        o.tfEdit.text(), o.Dcf1Edit.text(), o.DcoreEdit.text(),
    )
    # Cane OD beyond the jacket bore: the schematic renders the
    # collision, but the solver handoff must be refused.
    s.odcEdit.setText("9.5")
    assert not s.pushButton.isEnabled()
    assert s.pushButton.toolTip()
    with pytest.raises(ScalingError):
        s.build_handoff()
    # A bypassed push leaves every solver tab untouched.
    window._on_scaling_push()
    assert j.D0Edit.text() == snap[0]
    assert j.d0Edit.text() == snap[1]
    assert c.ncapSpinBox.value() == snap[2]
    assert c.nestedSpinBox.value() == snap[3]
    assert c.dcEdits[0].text() == snap[4]
    assert c.dccEdits[0].text() == snap[5]
    assert o.tfEdit.text() == snap[6]
    assert o.Dcf1Edit.text() == snap[7]
    assert o.DcoreEdit.text() == snap[8]
    # Restoring the cane re-enables a valid push.
    s.odcEdit.setText("3.8")
    assert s.pushButton.isEnabled()
    handoff = s.build_handoff()
    assert handoff.D0 > handoff.d0 > 0.0


def test_scaling_push_rolls_back_on_solver_validation_failure(
    window: MainWindow, monkeypatch
) -> None:
    """A solver-side validation failure restores the previous values."""
    s = window.scaling_tab
    j = window.jacket_tab
    c = window.capillaries_tab
    o = window.optimization_tab
    before = (
        j.D0Edit.text(), j.d0Edit.text(),
        c.ncapSpinBox.value(), c.nestedSpinBox.value(),
        c.dcEdits[0].text(), o.tfEdit.text(),
    )

    def _boom(inputs, opt):
        raise TargetError("synthetic derived-target failure")

    monkeypatch.setattr("app.main_window.compute_derived_targets", _boom)
    s.pushButton.click()
    assert j.D0Edit.text() == before[0]
    assert j.d0Edit.text() == before[1]
    assert c.ncapSpinBox.value() == before[2]
    assert c.nestedSpinBox.value() == before[3]
    assert c.dcEdits[0].text() == before[4]
    assert o.tfEdit.text() == before[5]
    assert "Push rejected" in window.statusBar().currentMessage()
    # The rolled-back tabs remain fully solver-consistent.
    inputs = window.build_inputs()
    inputs.validate()
    opt = o.to_inputs(inputs.nb_nested)
    opt.validate(inputs.nb_nested)
    compute_derived_targets(inputs, opt)


def test_scaling_ui_state_round_trip(qapp, tmp_path, make_window) -> None:
    """Scaling-tab edits survive a config save / reload cycle."""
    cfg = tmp_path / "cfg.json"
    win = make_window(config_path=cfg)
    win.scaling_tab.sieEdit.setText("1.75")
    cleanup_widget(qapp, win)
    win2 = make_window(config_path=cfg)
    assert win2.scaling_tab.sieEdit.text() == "1.75"
    cleanup_widget(qapp, win2)


def test_scaling_persistence_round_trip_forward(
    qapp, tmp_path, make_window
) -> None:
    """Forward-mode Cane & Stack state (edits, sliders, Stage-1
    stack) survives a close / reopen round trip without clobber."""
    cfg = tmp_path / "fwd.json"
    win = make_window(config_path=cfg)
    s = win.scaling_tab
    # Custom edits on top of the startup defaults: with the preset
    # combo gone, the restored values must survive verbatim.
    s.nestedSpinBox.setValue(2)
    s.ncapSpinBox.setValue(7)
    s.couplingCombo.setCurrentText("Legacy Excel")
    s.odcEdit.setText("3.71")
    s.sieEdit.setText("1.65")
    s.sjEdit.setText("41.5")
    s.sceEdits[0].setText("2.35")
    s.stackParamEdit.setText("2.7")
    s.sieStEdit.setText("1.62")
    s.scestEdits[0].setText("1.9")
    s.stackForwardButton.click()
    assert s._stack is not None
    assert not hasattr(s, "stackResultLabel")
    assert "Direction: Cane → Stack" in s.caneStackMetaLabel.text()
    before = s.collect_state()
    assert "s_stack" in before
    for legacy in (
        "preset",
        "unit",
        "submode",
        "tsleeve",
        "stack_spec",
        "stack_param",
    ):
        assert legacy not in before
    cleanup_widget(qapp, win)

    win2 = make_window(config_path=cfg)
    t = win2.scaling_tab
    assert t.modeCombo.currentText() == MODE_FORWARD
    assert t.couplingCombo.currentText() == "Legacy Excel"
    assert t.nestedSpinBox.value() == 2
    assert t.ncapSpinBox.value() == 7
    # Every persisted field is restored verbatim (edits, sliders,
    # stack params, flags, s_stack, stack_computed).
    assert t.collect_state() == before
    # Paired sliders follow the restored factor edits.
    assert t.sjSlider.value() == 415
    assert t.sieSlider.value() == 165
    assert t.sceSliders[0].value() == 235
    # Startup defaults must not clobber the custom edits.
    assert read_double(t.odcEdit) == pytest.approx(3.71, rel=1e-9)
    # Stage-1 stack readout recomputed (non-placeholder).
    assert t._stack is not None
    assert "Direction: Cane → Stack" in t.caneStackMetaLabel.text()
    # Forward left-pane order: cane -> jacket -> factors -> fiber.
    order = [
        t.left_layout.indexOf(b)
        for b in (t.caneBox, t.jacketBox, t.factorsBox, t.fiberBox)
    ]
    assert order == sorted(order)
    cleanup_widget(qapp, win2)


def test_scaling_stack_render_all_nested_capillaries(
    qapp, make_window
) -> None:
    """Stage-1 stack readout lists d_st/t_st for every enabled nested
    capillary (1..nb) and omits disabled indices (nb+1..3)."""
    win = make_window()
    s = win.scaling_tab
    # Graded stack-ring expansions (defaults 2.0 / 1.9 / 1.8) keep
    # nested draws feasible for nb = 1, 2 and 3 alike.
    for nb in (1, 2, 3):
        s.nestedSpinBox.setValue(nb)
        s.stackForwardButton.click()
        stack = s._stack
        assert stack is not None
        assert len(stack.d_st) == nb
        assert "Scaling error" not in s.statusLabel.text()
        table = s.caneStackTable
        # 4 outer-tube rows + 4 rows per enabled nested ring.
        assert table.rowCount() == 4 + 4 * nb
        for i, (d, t) in enumerate(
            zip(stack.d_st, stack.t_st, strict=True), start=1
        ):
            d_cell = table.item(4 + 4 * (i - 1), 1).text()
            t_cell = table.item(4 + 4 * (i - 1) + 3, 1).text()
            assert d_cell == f"{d * 1e3:.6g}"
            assert t_cell == f"{t * 1e3:.6g}"
        # Rows for disabled rings (nb+1..3) are absent entirely.
        labels = [table.item(r, 0).text() for r in range(table.rowCount())]
        for i in range(nb + 1, 4):
            assert not any(lab.startswith(f"ID_c{i} ") for lab in labels)
            assert not any(
                lab.startswith(f"thickness_c{i} ") for lab in labels
            )


def test_scaling_persistence_round_trip_backcalc(
    qapp, tmp_path, make_window
) -> None:
    """Back-calc (nested=2) state round-trips through a config."""
    cfg = tmp_path / "back.json"
    win = make_window(config_path=cfg)
    s = win.scaling_tab
    s.modeCombo.setCurrentText(MODE_BACKCALC)
    s.nestedSpinBox.setValue(2)
    s.ncapSpinBox.setValue(6)
    # Preset-0-like target fiber (µm) / jacket / OD_c (mm), proven
    # feasible, with small custom tweaks.
    s.dfEdit.setText("262")
    s.dcorefEdit.setText("41")
    s.dfEdits[0].setText("26.5")
    s.tfEdits[0].setText("0.31")
    s.dfEdits[1].setText("13.2")
    s.tfEdits[1].setText("0.21")
    s.odjEdit.setText("10.0")
    s.idjEdit.setText("4.0")
    s.odcEdit.setText("3.8")
    s.sieEdit.setText("1.55")
    s.sceEdits[0].setText("2.45")
    s.sceEdits[1].setText("1.95")
    assert s._result is not None
    s.stackForwardButton.click()
    assert s._stack is not None
    before = s.collect_state()
    cleanup_widget(qapp, win)

    win2 = make_window(config_path=cfg)
    t = win2.scaling_tab
    assert t.modeCombo.currentText() == MODE_BACKCALC
    assert t.nestedSpinBox.value() == 2
    # Back-calc deterministically re-solves the same cane from the
    # restored fiber/jacket/OD_c, so the full state must match.
    assert t.collect_state() == before
    # Back-calc left-pane order leads with the target fiber.
    assert t.left_layout.indexOf(t.fiberBox) < t.left_layout.indexOf(
        t.caneBox
    )
    # Stage-1 stack readout restored, not the placeholder.
    assert t._stack is not None
    assert "Direction: Cane → Stack" in t.caneStackMetaLabel.text()
    cleanup_widget(qapp, win2)


def test_scaling_persistence_about_to_quit(
    qapp, tmp_path, make_window
) -> None:
    """Cmd+Q / QApplication.quit() style exits persist Cane & Stack."""
    cfg = tmp_path / "quit.json"
    win = make_window(config_path=cfg)
    win.scaling_tab.sieEdit.setText("1.9")
    # Direct slot call (what quit() invokes through aboutToQuit),
    # without win.close().
    win._on_about_to_quit()
    payload = json.loads(cfg.read_text())
    assert payload["ui_state"]["scaling"]["sie"] == "1.9"

    # The real aboutToQuit signal reaches the same save path.
    win2 = make_window(config_path=cfg)
    win2.scaling_tab.sieEdit.setText("2.1")
    qapp.aboutToQuit.emit()
    payload = json.loads(cfg.read_text())
    assert payload["ui_state"]["scaling"]["sie"] == "2.1"
    # Slots cleaned up: a second emission is a no-op for this window.
    qapp.aboutToQuit.emit()

    win3 = make_window(config_path=cfg)
    assert win3.scaling_tab.sieEdit.text() == "2.1"


def test_scaling_autosave_debounce(qapp, tmp_path, make_window) -> None:
    """Scaling edits arm the debounced autosave; config loads do not."""
    cfg = tmp_path / "debounce.json"
    win = make_window(config_path=cfg)
    assert not win._autosave_timer.isActive()
    win.scaling_tab.sieEdit.setText("1.55")
    assert win._autosave_timer.isActive()
    # Firing the debounce persists the edit to config_path.
    win._autosave_timer.timeout.emit()
    payload = json.loads(cfg.read_text())
    assert payload["ui_state"]["scaling"]["sie"] == "1.55"
    cleanup_widget(qapp, win)

    # Loading a config never re-arms the debounce timer...
    win2 = make_window(config_path=cfg)
    assert not win2._autosave_timer.isActive()
    # ...but a fresh user edit does.
    win2.scaling_tab.sjEdit.setText("44.0")
    assert win2._autosave_timer.isActive()
    cleanup_widget(qapp, win2)


def test_scaling_legacy_config_migration(qapp, tmp_path, make_window) -> None:
    """Legacy global-unit / preset / stack-spec keys load cleanly.

    * A legacy ``"unit": "µm"`` state (cane / jacket in µm) migrates
      into the fixed mm cane / jacket edits.
    * A legacy ``"unit": "mm"`` state (fiber in mm) migrates into the
      fixed µm fiber edits.
    * ``"preset"`` is ignored; ``"stack_param"`` is honoured only when
      the legacy spec was ``"S_stack"`` (or unset).
    """
    cfg = tmp_path / "legacy.json"
    win = make_window(config_path=cfg)
    s = win.scaling_tab
    df_default = read_double(s.dfEdit)
    assert df_default == pytest.approx(260.0, abs=1.0)  # µm defaults
    s.sieEdit.setText("1.71")
    cleanup_widget(qapp, win)
    payload = json.loads(cfg.read_text())
    scaling = payload["ui_state"]["scaling"]
    del scaling["stack_computed"]
    del scaling["s_stack"]
    scaling["preset"] = 2
    scaling["submode"] = "Manual S_j (+ t_sleeve)"
    scaling["tsleeve"] = "0.5"
    scaling["stack_spec"] = "ID_stack"
    scaling["stack_param"] = "3.1"

    # Legacy µm state: cane / jacket edits scale by 1e-3 into mm.
    scaling["unit"] = "µm"
    cfg.write_text(json.dumps(payload))
    win2 = make_window(config_path=cfg)
    t = win2.scaling_tab
    assert "submode" not in t.collect_state()
    assert "tsleeve" not in t.collect_state()
    assert t.sieEdit.text() == "1.71"
    assert read_double(t.odcEdit) == pytest.approx(0.0038, rel=1e-6)
    assert read_double(t.odjEdit) == pytest.approx(0.01, rel=1e-6)
    # Fiber edits were already µm in the legacy state: untouched.
    assert read_double(t.dfEdit) == pytest.approx(df_default, rel=1e-6)
    # An ID_stack spec never maps onto S_stack: the default 2.5 stays.
    assert read_double(t.stackParamEdit) == pytest.approx(2.5, rel=1e-9)
    assert t._stack is None
    assert not hasattr(t, "stackResultLabel")
    # Unpopulated table: placeholder meta label and "--" cells.
    assert "populate" in t.caneStackMetaLabel.text()
    assert t.caneStackTable.item(0, 1).text() == "--"
    cleanup_widget(qapp, win2)

    # Legacy mm state: fiber edits scale by 1e3 into µm; an S_stack
    # spec lets the legacy stack_param through verbatim.
    scaling["unit"] = "mm"
    scaling["df"] = "0.3"
    scaling["stack_spec"] = "S_stack"
    cfg.write_text(json.dumps(payload))
    win3 = make_window(config_path=cfg)
    t3 = win3.scaling_tab
    assert read_double(t3.dfEdit) == pytest.approx(300.0, rel=1e-6)
    assert read_double(t3.odcEdit) == pytest.approx(3.8, rel=1e-6)
    assert read_double(t3.stackParamEdit) == pytest.approx(3.1, rel=1e-9)
    cleanup_widget(qapp, win3)


# ---------------------------------------------------------------------------
# A9: un-elided tab bar
# ---------------------------------------------------------------------------


def test_tab_bar_never_elides(qapp, window: MainWindow) -> None:
    """All six tab labels stay fully visible, even at narrow widths."""
    tabs = window.tabs
    bar = tabs.tabBar()
    assert tabs.elideMode() == Qt.TextElideMode.ElideNone
    assert bar.elideMode() == Qt.TextElideMode.ElideNone
    assert not bar.expanding()
    fm = bar.fontMetrics()
    window.show()
    for width in (1280, 900, 760):
        window.resize(width, 800)
        qapp.processEvents()
        for j in range(tabs.count()):
            text = tabs.tabText(j)
            assert "…" not in text
            assert bar.tabRect(j).width() >= fm.horizontalAdvance(text)


# ---------------------------------------------------------------------------
# A10: factor sliders & enlarged diagrams
# ---------------------------------------------------------------------------


def test_scaling_factor_slider_sync(qapp, make_window) -> None:
    """Slider <-> edit sync, live recompute, no out-of-range clobber."""
    win = make_window()
    s = win.scaling_tab
    # Startup defaults load S_j with exactly 2 decimals.
    assert re.fullmatch(r"\d+\.\d{2}", s.sjEdit.text())
    # Slider -> edit (S_j formats with 2 decimals, others with 2).
    s.sjSlider.setValue(410)
    assert s.sjEdit.text() == "41.00"
    s.sieSlider.setValue(250)
    assert s.sieEdit.text() == "2.50"
    s.sceSliders[0].setValue(330)
    assert s.sceEdits[0].text() == "3.30"
    # Live recomputation while dragging the slider.
    result_before = s._result
    assert result_before is not None
    s.sjSlider.setValue(420)
    assert s._result is not None
    assert s._result is not result_before
    # Edit -> slider (in range).
    s.sieEdit.setText("2.5")
    assert s.sieSlider.value() == 250
    s.sceEdits[0].setText("3.3")
    assert s.sceSliders[0].value() == 330
    # Out-of-range typed value is never clobbered nor clamped in the
    # edit; only the paired slider clamps to its own range.
    s.sjEdit.setText("350.0")
    assert s.sjEdit.text() == "350.0"
    assert s.sjSlider.value() == 2000


def test_scaling_sce_slider_gating(qapp, make_window) -> None:
    """nestedSpinBox gates the S_ce slider rows like the edits."""
    win = make_window()
    s = win.scaling_tab
    s.nestedSpinBox.setValue(3)
    assert all(sl.isEnabled() for sl in s.sceSliders)
    s.nestedSpinBox.setValue(1)
    assert s.sceSliders[0].isEnabled()
    assert not s.sceSliders[1].isEnabled()
    assert not s.sceSliders[2].isEnabled()


def test_scaling_right_pane_scroll_and_titles(qapp, make_window) -> None:
    """Right pane is scrollable; canvas titles never clip the figure."""
    win = make_window()
    s = win.scaling_tab
    assert isinstance(s.rightScroll, QScrollArea)
    for view in (s.caneCanvas, s.fiberCanvas):
        assert view.minimumHeight() >= 380
        fig = view.figure
        view.canvas.resize(560, 460)
        qapp.processEvents()
        renderer = view.canvas.get_renderer()
        bbox = view.ax.title.get_window_extent(renderer).transformed(
            fig.transFigure.inverted()
        )
        assert bbox.y1 <= 0.995
        assert bbox.x0 >= 0.0
        assert bbox.x1 <= 1.0


def test_scaling_cross_section_wheel_scrolls_right_pane(
    qapp, make_window
) -> None:
    """Plain wheel over the cane canvas scrolls the right pane.

    Neutral-mode wheel is forwarded to ``rightScroll`` (plot limits and
    ``_user_zoomed`` untouched); Ctrl+Wheel still zooms the plot without
    scrolling the pane.
    """
    win = make_window()
    win.resize(1280, 800)
    s = win.scaling_tab
    win.tabs.setCurrentWidget(s)
    win.show()
    qapp.processEvents()
    bar = s.rightScroll.verticalScrollBar()
    assert bar.maximum() > 0
    bar.setValue(0)

    xlim_before = s.caneCanvas.ax.get_xlim()
    QApplication.sendEvent(
        s.caneCanvas.canvas, wheel_event(s.caneCanvas.canvas)
    )
    qapp.processEvents()
    assert bar.value() > 0
    assert s.caneCanvas._user_zoomed is False
    assert s.caneCanvas.ax.get_xlim() == xlim_before

    # Ctrl+Wheel zooms the plot instead of scrolling the pane.
    bar.setValue(0)
    canvas = s.caneCanvas.canvas
    ctrl_wheel = QWheelEvent(
        QPointF(canvas.width() / 2.0, canvas.height() / 2.0),
        QPointF(120.0, 120.0),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.ControlModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(canvas, ctrl_wheel)
    qapp.processEvents()
    assert s.caneCanvas._user_zoomed is True
    assert bar.value() == 0


def _assert_scaled_axes(view, unit: str, r_outer_m: float) -> None:
    """Unit-accurate ticks / labels / symmetric limits on one canvas."""
    ax = view.ax
    scale = 500.0 if unit == "mm" else 5e5
    expected = r_outer_m * scale * 1.15
    assert ax.get_xlabel() == f"x [{unit}]"
    assert ax.get_ylabel() == f"y [{unit}]"
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    assert x1 == pytest.approx(expected, rel=1e-9)
    assert y1 == pytest.approx(expected, rel=1e-9)
    assert x0 == pytest.approx(-x1, rel=1e-9)
    assert y0 == pytest.approx(-y1, rel=1e-9)
    # MaxNLocator may emit out-of-range ticks (Matplotlib clips them at
    # render time); the in-range set must be sparse and non-empty.
    for axis, lo, hi in ((ax.xaxis, x0, x1), (ax.yaxis, y0, y1)):
        ticks = [
            float(t.get_text().replace("−", "-"))
            for t in axis.get_ticklabels()
            if t.get_text()
        ]
        in_range = [v for v in ticks if lo <= v <= hi]
        assert 2 <= len(in_range) <= 6, f"{unit} ticks: {ticks}"


def test_scaling_tab_canvas_axis_scales(qapp, make_window) -> None:
    """Cane / fiber schematics carry unit-accurate axis scales.

    Fixed per-section units: the cane schematic renders in mm, the
    final-fiber schematic in µm.
    """
    win = make_window()
    s = win.scaling_tab
    assert s._result is not None
    _assert_scaled_axes(s.caneCanvas, "mm", s._result.stages["E"].OD_j)
    _assert_scaled_axes(s.fiberCanvas, "µm", s._result.stages["I"].OD_j)


def _canvas_label_bboxes(view):
    """Figure-fraction bboxes of the title, labels, in-range ticks.

    A real ``draw()`` is required first: Matplotlib only computes the
    axis-label auto offsets (below the tick labels) at draw time, so a
    never-drawn label reports a degenerate bbox pinned at the figure
    origin.  Out-of-range MaxNLocator ticks are skipped — Matplotlib
    clips and never renders them.
    """
    view.canvas.draw()
    renderer = view.canvas.get_renderer()
    inv = view.figure.transFigure.inverted()

    def _frac(artist):
        return artist.get_window_extent(renderer).transformed(inv)

    yield "title", _frac(view.ax.title)
    yield "xlabel", _frac(view.ax.xaxis.label)
    yield "ylabel", _frac(view.ax.yaxis.label)
    xlim, ylim = view.ax.get_xlim(), view.ax.get_ylim()
    for tick in view.ax.get_xticklabels():
        text = tick.get_text()
        if text:
            value = float(text.replace("−", "-"))
            if xlim[0] <= value <= xlim[1]:
                yield f"xtick {text}", _frac(tick)
    for tick in view.ax.get_yticklabels():
        text = tick.get_text()
        if text:
            value = float(text.replace("−", "-"))
            if ylim[0] <= value <= ylim[1]:
                yield f"ytick {text}", _frac(tick)


def test_scaling_tab_canvas_labels_never_clip(qapp, make_window) -> None:
    """Title, axis labels and in-range ticks stay inside the figure."""
    import logging

    win = make_window()
    s = win.scaling_tab
    messages: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    handler = _Capture()
    logger = logging.getLogger("matplotlib.font_manager")
    logger.addHandler(handler)
    try:
        assert s._result is not None
        # Fixed per-section units: cane canvas in mm, fiber in µm.
        for view, unit in ((s.caneCanvas, "mm"), (s.fiberCanvas, "µm")):
            # Both the live 1280x800 canvas size and the tab's
            # enlarged 420 px diagram size, at the canvas dpi=100.
            for width, height in ((442, 420), (560, 460)):
                view.canvas.resize(width, height)
                view.figure.set_size_inches(width / 100, height / 100)
                qapp.processEvents()
                artists = list(_canvas_label_bboxes(view))
                assert len(artists) > 5, "missing tick labels"
                for name, bbox in artists:
                    assert bbox.x0 >= 0.01, f"{unit} {name}: {bbox}"
                    assert bbox.x1 <= 0.99, f"{unit} {name}: {bbox}"
                    assert bbox.y0 >= 0.01, f"{unit} {name}: {bbox}"
                    assert bbox.y1 <= 0.99, f"{unit} {name}: {bbox}"
    finally:
        logger.removeHandler(handler)
    assert not messages, f"findfont warnings: {messages}"


# ---------------------------------------------------------------------------
# A11: cane/jacket overlap feasibility, back-calc UX & canvas interactivity
# ---------------------------------------------------------------------------


def test_scaling_tab_cane_overlaps_jacket(qapp, make_window) -> None:
    """OD_c > ID_j flips the badges, status and renders the collision."""
    win = make_window()
    s = win.scaling_tab
    s.idjEdit.setText("3.0")  # jacket bore smaller than the 3.8 mm cane
    qapp.processEvents()
    assert s._result is not None
    assert s._result.feasibility.cane_fits_jacket is False
    assert s._result.feasibility.all_ok is False
    assert s._flag_badges["cane_fits_jacket"].is_ok is False
    assert s.allOkBadge.is_ok is False
    text = s.statusLabel.text()
    assert "OD_c" in text and "ID_j" in text
    # The cane schematic draws the OD_c boundary overlapping the
    # jacket bore, in warning red and above the cyan jacket annulus.
    scale = 500.0  # metres (diameters) -> displayed radii (mm)
    stage_e = s._result.stages["E"]
    r_cane = stage_e.OD_cane * scale
    assert r_cane > stage_e.ID_j * scale
    boundaries = [
        p for p in s.caneCanvas.ax.patches
        if isinstance(p, Circle)
        and math.isclose(p.get_radius(), r_cane, rel_tol=1e-9)
    ]
    assert boundaries
    assert to_hex(boundaries[0].get_edgecolor()) == "#f87171"
    assert boundaries[0].get_zorder() > 1
    # The default view bounds now include the oversized cane.
    assert s.caneCanvas.ax.get_xlim()[1] >= r_cane
    # Back to a fitting cane: flag and badges turn green again.
    s.idjEdit.setText("4.0")
    qapp.processEvents()
    assert s._result is not None
    assert s._result.feasibility.cane_fits_jacket is True
    assert s.allOkBadge.is_ok is True


def test_scaling_backcalc_hides_submode_and_reorders(
    qapp, make_window
) -> None:
    """Back-calc hides the sub-mode row and leads with the fiber box."""
    win = make_window()
    s = win.scaling_tab

    def order(boxes):
        return [s.left_layout.indexOf(b) for b in boxes]

    # Forward mode: cane < jacket < factors < fiber, above the stack.
    fwd = order((s.caneBox, s.jacketBox, s.factorsBox, s.fiberBox))
    assert fwd == sorted(fwd)
    assert all(i >= 0 for i in fwd)

    s.modeCombo.setCurrentText(MODE_BACKCALC)
    qapp.processEvents()
    assert not hasattr(s, "subModeCombo")
    assert not hasattr(s, "tSleeveEdit")
    assert not s.odcEdit.isReadOnly()
    assert s.dcorecEdit.isReadOnly()
    assert all(e.isReadOnly() for e in s.dcEdits)
    assert all(e.isReadOnly() for e in s.tcEdits)
    back = order((s.fiberBox, s.factorsBox, s.jacketBox, s.caneBox))
    assert back == sorted(back)
    assert back[0] < s.left_layout.indexOf(s.stackBox)
    # The pinned FIXED_JACKET back-calculation still recovers a
    # consistent preset cane.
    assert s._result is not None
    assert s._result.feasibility.all_ok

    s.modeCombo.setCurrentText(MODE_FORWARD)
    qapp.processEvents()
    assert not s.dcorecEdit.isReadOnly()
    assert not any(e.isReadOnly() for e in s.dcEdits)
    assert not any(e.isReadOnly() for e in s.tcEdits)
    fwd = order((s.caneBox, s.jacketBox, s.factorsBox, s.fiberBox))
    assert fwd == sorted(fwd)


def test_scaling_backcalc_hides_import_cane_image_button(
    qapp, make_window
) -> None:
    """The cane SEM import row is Forward-only: Back-calc hides the
    button and its row label; returning to Forward shows them again."""
    win = make_window()
    s = win.scaling_tab
    assert s.modeCombo.currentText() == MODE_FORWARD
    assert s.importCaneSemButton.isVisibleTo(s)
    assert s.importCaneSemLabel.isVisibleTo(s)

    s.modeCombo.setCurrentText(MODE_BACKCALC)
    qapp.processEvents()
    assert not s.importCaneSemButton.isVisibleTo(s)
    assert not s.importCaneSemLabel.isVisibleTo(s)

    s.modeCombo.setCurrentText(MODE_FORWARD)
    qapp.processEvents()
    assert s.importCaneSemButton.isVisibleTo(s)
    assert s.importCaneSemLabel.isVisibleTo(s)


def test_scaling_tab_has_no_backcalc_button(qapp, make_window) -> None:
    """The redundant 'Solve Back-Calc' button is gone (live recompute)."""
    win = make_window()
    s = win.scaling_tab
    assert isinstance(s, ScalingTab)
    assert not hasattr(s, "backcalcButton")


def test_scaling_tab_simplified_controls_and_fixed_units(
    qapp, make_window
) -> None:
    """Preset / unit / fiber-SEM / stack-spec selectors are gone; the
    startup defaults load in fixed per-section units (mm / µm)."""
    win = make_window()
    s = win.scaling_tab
    for attr in (
        "presetCombo",
        "unitCombo",
        "importFiberSemButton",
        "stackInverseButton",
        "stackSpecCombo",
    ):
        assert not hasattr(s, attr), attr
    assert hasattr(s, "importCaneSemButton")
    assert s.stackForwardButton.text() == "Cane -> Stack"
    assert s.stackParamLabel.text() == "S_stack (–)"
    # Fixed per-section unit titles.
    assert s.caneBox.title() == "Cane (stage E) [mm]"
    assert s.jacketBox.title() == "Jacket [mm]"
    assert s.fiberBox.title() == "Desired fiber (stage I, optional) [µm]"
    assert s.tableBox.title() == "Stages E → I"
    # Stage headers: units per column, no "as built" anywhere.
    for col in range(1, 6):
        item = s.stageTable.horizontalHeaderItem(col)
        assert item is not None
        header = item.text()
        tip = item.toolTip().lower()
        assert "as built" not in header.lower()
        assert "as built" not in tip
        if col <= 4:  # stages E-H
            assert "[mm]" in header
        else:  # stage I
            assert "[µm]" in header
    # Startup defaults: valid finite stages E-I, OD_f ~ 260 µm.
    assert s._result is not None
    assert s._result.feasibility.all_ok
    for name in ("E", "F", "G", "H", "I"):
        assert math.isfinite(s._result.stages[name].zeta)
    assert read_double(s.dfEdit) == pytest.approx(260.0, abs=1.0)
    assert read_double(s.odcEdit) == pytest.approx(3.8, rel=1e-6)
    # S_stack-only Cane -> Stack run renders the table in mm.
    s.stackForwardButton.click()
    assert s._stack is not None
    assert "Direction: Cane → Stack" in s.caneStackMetaLabel.text()
    assert s.caneStackTable.item(0, 0).text().endswith("(mm)")


def test_scaling_backcalc_gates_sj_controls(qapp, make_window) -> None:
    """Back-calc disables S_j (auto-computed); Forward re-enables it."""
    win = make_window()
    s = win.scaling_tab
    assert isinstance(s, ScalingTab)
    assert s.sjSlider.isEnabled()
    assert s.sjEdit.isEnabled()
    s.modeCombo.setCurrentText(MODE_BACKCALC)
    qapp.processEvents()
    assert not s.sjSlider.isEnabled()
    assert not s.sjEdit.isEnabled()
    assert "computed automatically" in s.sjEdit.toolTip()
    assert "computed automatically" in s.sjSlider.toolTip()
    # Live back-calc still refreshes the (disabled) S_j edit + slider:
    # 2-decimal text, slider synced at the x10 factor scale.
    s.odjEdit.setText("10.5")
    qapp.processEvents()
    assert re.fullmatch(r"\d+\.\d{2}", s.sjEdit.text())
    s.dfEdit.setText("270")  # target fiber D_f in µm
    qapp.processEvents()
    assert re.fullmatch(r"\d+\.\d{2}", s.sjEdit.text())
    assert s.sjSlider.value() == round(read_double(s.sjEdit) * 10)
    # Switching back to Forward re-enables both S_j controls.
    s.modeCombo.setCurrentText(MODE_FORWARD)
    qapp.processEvents()
    assert s.sjSlider.isEnabled()
    assert s.sjEdit.isEnabled()
    assert s.sjEdit.toolTip() == "Jacket draw ratio S_j"


def test_stage_table_descriptive_headers(qapp, make_window) -> None:
    """Stage table E-I headers are two-line, descriptive and tipped."""
    win = make_window()
    s = win.scaling_tab
    for col, prefix in enumerate(("E:", "F:", "G:", "H:", "I:"), 1):
        item = s.stageTable.horizontalHeaderItem(col)
        assert item is not None
        text = item.text()
        assert text.startswith(prefix)
        assert "\n" in text  # two-line header, not a bare single letter
        assert item.toolTip()
    assert s.stageTable.horizontalHeader().minimumHeight() >= 40


def test_cross_section_capillary_walls_are_wedges(qapp, make_window) -> None:
    """Capillary walls render as true data-coordinate Wedge annuli."""
    win = make_window()
    s = win.scaling_tab
    assert s._result is not None
    # Fixed per-section units: cane canvas in mm, fiber canvas in µm.
    for view, stage, scale in (
        (s.caneCanvas, s._result.stages["E"], 500.0),
        (s.fiberCanvas, s._result.stages["I"], 5e5),
    ):
        wedges = [p for p in view.ax.patches if isinstance(p, Wedge)]
        assert wedges
        r_outer = stage.Delta[0] * scale
        r_bore = stage.d[0] * scale
        # Matplotlib 3.11 removed Wedge.get_radius()/get_width();
        # the public attributes ``r`` / ``width`` are the API.
        ring1 = [
            w for w in wedges
            if math.isclose(w.r, r_outer, rel_tol=1e-9)
        ]
        assert ring1
        # The Wedge annulus width equals the physical wall thickness
        # (doubling t_i would double the rendered geometric width).
        for w in ring1:
            assert w.width == pytest.approx(
                r_outer - r_bore, rel=1e-9
            )
        # The capillary bores are clean dark background circles.
        bores = [
            p for p in view.ax.patches
            if isinstance(p, Circle)
            and math.isclose(p.get_radius(), r_bore, rel_tol=1e-9)
        ]
        assert bores


def test_cross_section_canvas_zoom_controls(qapp, make_window) -> None:
    """+/- zoom, user-zoom persistence and Reset restore defaults."""
    win = make_window()
    s = win.scaling_tab
    view = s.caneCanvas
    assert not view.slider_row.isVisibleTo(view)
    assert view.nav_row.isVisibleTo(view)
    ax = view.ax
    width0 = ax.get_xlim()[1] - ax.get_xlim()[0]
    # "+" narrows the view, "-" widens it.
    view.zoomInBtn.click()
    nx = ax.get_xlim()
    assert (nx[1] - nx[0]) < width0
    view.zoomOutBtn.click()
    view.zoomOutBtn.click()
    wx = ax.get_xlim()
    assert (wx[1] - wx[0]) > width0
    # A live geometry update in the same unit preserves the user zoom.
    view.zoomInBtn.click()
    zx, zy = ax.get_xlim(), ax.get_ylim()
    s.sieEdit.setText("1.7")
    qapp.processEvents()
    assert ax.get_xlim() == zx
    assert ax.get_ylim() == zy
    assert view._user_zoomed
    # Reset restores the exact default +/-1.15 * r_max limits.
    view.resetBtn.click()
    assert s._result is not None
    stage_e = s._result.stages["E"]
    expected = max(
        stage_e.OD_j, stage_e.D_core, stage_e.OD_cane
    ) * 500.0 * 1.15
    rx, ry = ax.get_xlim(), ax.get_ylim()
    assert rx[1] == pytest.approx(expected, rel=1e-9)
    assert rx[0] == pytest.approx(-expected, rel=1e-9)
    assert ry[1] == pytest.approx(expected, rel=1e-9)
    assert ry[0] == pytest.approx(-expected, rel=1e-9)
    assert not view._user_zoomed


def test_scaling_cross_section_hover_does_not_resize_canvases(
    qapp, make_window
) -> None:
    """Hover coordinate readout changes never resize the canvases.

    The ``coordLabel`` is horizontally ignored / vertically fixed with
    no word wrap, so its (monospaced, fixed-decimal) text changes
    cannot push the nav row height or the Matplotlib canvas geometry
    at the canonical 1280x800 window size.
    """
    win = make_window()
    win.resize(1280, 800)
    win.show()
    qapp.processEvents()
    s = win.scaling_tab
    for view in (s.caneCanvas, s.fiberCanvas):
        policy = view.coordLabel.sizePolicy()
        assert (
            policy.horizontalPolicy() == QSizePolicy.Policy.Ignored
        )
        assert policy.verticalPolicy() == QSizePolicy.Policy.Fixed
        assert not view.coordLabel.wordWrap()
        assert (
            view.nav_row.sizePolicy().verticalPolicy()
            == QSizePolicy.Policy.Fixed
        )

    def _sizes():
        return (
            s.caneCanvas.size(), s.caneCanvas.canvas.size(),
            s.fiberCanvas.size(), s.fiberCanvas.canvas.size(),
            s.caneCanvas.nav_row.height(),
            s.fiberCanvas.nav_row.height(),
        )

    baseline = _sizes()
    samples = [
        (1.25, -0.5),
        (1e-7, -1e-7),
        (-12345.6789, 9876.5432),
        (None, None),
    ]
    near_zero_text = ""
    for x, y in samples:
        for view in (s.caneCanvas, s.fiberCanvas):
            view._on_motion(
                SimpleNamespace(inaxes=view.ax, xdata=x, ydata=y)
            )
        qapp.processEvents()
        assert _sizes() == baseline
        if (x, y) == (1e-7, -1e-7):
            near_zero_text = s.caneCanvas.coordLabel.text()
    # Near-zero values format without scientific notation or a
    # "-0.000" flicker, and (None, None) resets the readout.
    assert "e-" not in near_zero_text
    assert "-0.000" not in near_zero_text
    assert near_zero_text.startswith("x=")
    assert s.caneCanvas.coordLabel.text() == "x = --, y = --"
    assert s.fiberCanvas.coordLabel.text() == "x = --, y = --"


# ---------------------------------------------------------------------------
# A8.5: cane & stack parameter table (right pane, below the schematics)
# ---------------------------------------------------------------------------


def _cs_labels(s: ScalingTab) -> list[str]:
    """Row labels of the Cane & Stack parameter table."""
    table = s.caneStackTable
    return [table.item(r, 0).text() for r in range(table.rowCount())]


def test_scaling_cane_stack_table_layout_and_headers(
    qapp, make_window
) -> None:
    """The comparison table sits in the right scroll pane, directly
    below the two schematics, with the three expected columns."""
    win = make_window()
    s = win.scaling_tab
    layout = s.rightScroll.widget().layout()
    assert isinstance(layout, QVBoxLayout)
    # Index 0 = flags box, 1 = stage table box, 2 = canvas row, 3 = ours.
    canvases = layout.itemAt(2).layout()
    assert canvases is not None
    assert canvases.indexOf(s.caneCanvas) == 0
    assert canvases.indexOf(s.fiberCanvas) == 1
    assert layout.indexOf(s.caneStackBox) == 3
    headers = [
        s.caneStackTable.horizontalHeaderItem(c).text()
        for c in range(s.caneStackTable.columnCount())
    ]
    assert headers == ["Parameter", "Stack (Stage 0)", "Cane (Stage E)"]
    assert s.caneStackBox.title() == "Cane & Stack parameter table [mm]"
    # Read-only and never collapsed inside the scroll pane.
    assert (
        s.caneStackTable.editTriggers()
        == QAbstractItemView.EditTrigger.NoEditTriggers
    )
    assert s.caneStackTable.minimumHeight() > 0
    assert s.caneStackTable.verticalHeader().isHidden()


def test_scaling_cane_stack_table_forward_populates(
    qapp, make_window
) -> None:
    """'Cane -> Stack' fills every Stack / Cane column and the meta
    line (direction + S_stack / S_ie,st / S_ce,st)."""
    win = make_window()
    s = win.scaling_tab
    assert s.caneStackTable.item(0, 1).text() == "--"
    s.stackForwardButton.click()
    stack, cane = s._stack, s._stack_cane
    assert stack is not None and cane is not None
    table = s.caneStackTable
    labels = _cs_labels(s)
    # 4 outer-tube rows + 4 per nested ring (default nb = 1).
    assert table.rowCount() == 8
    assert labels == [
        "ID_c (mm)",
        "OD_c (mm)",
        "ID_c/OD_c",
        "thickness_c (mm)",
        "ID_c1 (mm)",
        "OD_c1 (mm)",
        "ID_c1/OD_c1",
        "thickness_c1 (mm)",
    ]
    # Removed legacy envelope rows never reappear.
    for forbidden in ("_j", "ζ bundle env.", "D_core"):
        assert not any(forbidden in lab for lab in labels), forbidden
    meta = s.caneStackMetaLabel.text()
    assert "Cane → Stack" in meta
    assert "S_stack" in meta
    assert "S_ie,st" in meta
    assert "S_ce,st" in meta
    # Values match the stored stack / cane snapshots (SI -> mm).
    r_id = labels.index("ID_c (mm)")
    assert float(table.item(r_id, 1).text()) == pytest.approx(
        stack.ID_stack * 1e3, rel=1e-4
    )
    assert float(table.item(r_id, 2).text()) == pytest.approx(
        cane.zeta_c * 1e3, rel=1e-4
    )
    r_od = labels.index("OD_c (mm)")
    assert float(table.item(r_od, 1).text()) == pytest.approx(
        stack.OD_stack * 1e3, rel=1e-4
    )
    assert float(table.item(r_od, 2).text()) == pytest.approx(
        cane.OD_c * 1e3, rel=1e-4
    )
    r_wall = labels.index("thickness_c (mm)")
    assert float(table.item(r_wall, 1).text()) == pytest.approx(
        0.5 * (stack.OD_stack - stack.ID_stack) * 1e3, rel=1e-4
    )
    assert float(table.item(r_wall, 2).text()) == pytest.approx(
        0.5 * (cane.OD_c - cane.zeta_c) * 1e3, rel=1e-4
    )
    r_d = labels.index("ID_c1 (mm)")
    assert float(table.item(r_d, 1).text()) == pytest.approx(
        stack.d_st[0] * 1e3, rel=1e-4
    )
    assert float(table.item(r_d, 2).text()) == pytest.approx(
        cane.d_c[0] * 1e3, rel=1e-4
    )
    r_delta = labels.index("OD_c1 (mm)")
    assert float(table.item(r_delta, 1).text()) == pytest.approx(
        stack.Delta_st[0] * 1e3, rel=1e-4
    )
    assert float(table.item(r_delta, 2).text()) == pytest.approx(
        cane.Delta_c[0] * 1e3, rel=1e-4
    )
    r_t = labels.index("thickness_c1 (mm)")
    assert float(table.item(r_t, 1).text()) == pytest.approx(
        stack.t_st[0] * 1e3, rel=1e-4
    )
    assert float(table.item(r_t, 2).text()) == pytest.approx(
        cane.t_c[0] * 1e3, rel=1e-4
    )


def test_scaling_cane_stack_table_fixed_mm_units(qapp, make_window) -> None:
    """The comparison table always renders lengths in mm (fixed unit,
    no global toggle) while the ID/OD ratios stay dimensionless."""
    win = make_window()
    s = win.scaling_tab
    assert not hasattr(s, "unitCombo")
    s.stackForwardButton.click()
    stack = s._stack
    assert stack is not None
    table = s.caneStackTable
    labels = _cs_labels(s)
    for prefix in (
        "ID_c (", "OD_c (", "thickness_c (",
        "ID_c1 (", "OD_c1 (", "thickness_c1 (",
    ):
        lab = next(x for x in labels if x.startswith(prefix))
        assert lab.endswith("(mm)"), lab
    assert "ID_c/OD_c" in labels  # dimensionless: no unit suffix
    assert "ID_c1/OD_c1" in labels
    r_od = labels.index("OD_c (mm)")
    assert float(table.item(r_od, 1).text()) == pytest.approx(
        stack.OD_stack * 1e3, rel=1e-4
    )
    # Fiber-target edits (µm) never rescale the mm stack table.
    s.dfEdit.setText("255")
    qapp.processEvents()
    assert float(table.item(r_od, 1).text()) == pytest.approx(
        stack.OD_stack * 1e3, rel=1e-4
    )
    assert table.item(r_od, 0).text().endswith("(mm)")


def test_scaling_cane_stack_table_nested_reset(qapp, make_window) -> None:
    """A ring-count change drops the stale stack snapshot and re-shows
    the '--' placeholder rows and the populate hint."""
    win = make_window()
    s = win.scaling_tab
    s.stackForwardButton.click()
    assert s._stack is not None
    assert s.caneStackTable.item(0, 1).text() != "--"
    s.nestedSpinBox.setValue(2)
    assert s._stack is None
    assert s._stack_direction is None
    assert s._stack_cane is None
    assert s.caneStackTable.item(0, 1).text() == "--"
    assert "populate" in s.caneStackMetaLabel.text()
    # Two rings now: 4 + 4 * 2 placeholder rows.
    assert s.caneStackTable.rowCount() == 12
    assert _cs_labels(s) == [
        "ID_c (mm)", "OD_c (mm)", "ID_c/OD_c", "thickness_c (mm)",
        "ID_c1 (mm)", "OD_c1 (mm)", "ID_c1/OD_c1", "thickness_c1 (mm)",
        "ID_c2 (mm)", "OD_c2 (mm)", "ID_c2/OD_c2", "thickness_c2 (mm)",
    ]


def test_scaling_odc_decimal_typing_in_backcalc_and_forward(
    qapp, make_window
) -> None:
    """Typing decimals into OD_c preserves partial text in both modes."""
    win = make_window()
    s = win.scaling_tab
    for mode in (MODE_FORWARD, MODE_BACKCALC):
        s.modeCombo.setCurrentText(mode)
        qapp.processEvents()
        is_backcalc = mode == MODE_BACKCALC
        assert not s.odcEdit.isReadOnly()
        assert s.dcorecEdit.isReadOnly() is is_backcalc
        assert s.dcEdits[0].isReadOnly() is is_backcalc
        assert s.tcEdits[0].isReadOnly() is is_backcalc

        for sample in ("3.5", "3.05", "0.75"):
            s.odcEdit.clear()
            s.odcEdit.setFocus()
            for idx, ch in enumerate(sample):
                QTest.keyClicks(s.odcEdit, ch)
                qapp.processEvents()
                if sample[: idx + 1] == "3.":
                    assert s.odcEdit.text() == "3."
            assert s.odcEdit.text() == sample


def test_scaling_nested_fiber_defaults_in_micrometers(qapp) -> None:
    """Rings 2 & 3 on fresh startup initialize with µm fiber defaults."""
    s = ScalingTab()
    try:
        s.nestedSpinBox.setValue(2)
        qapp.processEvents()
        assert read_double(s.dfEdits[1]) == pytest.approx(13.0)
        assert read_double(s.tfEdits[1]) == pytest.approx(0.2)
        s.nestedSpinBox.setValue(3)
        qapp.processEvents()
        assert read_double(s.dfEdits[2]) == pytest.approx(6.5)
        assert read_double(s.tfEdits[2]) == pytest.approx(0.1)
    finally:
        cleanup_widget(qapp, s)
