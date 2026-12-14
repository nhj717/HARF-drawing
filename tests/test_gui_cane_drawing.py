"""Headless offscreen Qt GUI tests for the minimal Cane Drawing tab."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QTabWidget

from app.main_window import MainWindow
from app.widgets.plot_canvas import (
    CANE_AXIAL_VIEWS,
    INTERNAL_PRESSURES_VIEW,
    SCALING_FACTORS_VIEW,
    SCHEMATIC_VIEW,
)
from src.models import ChannelTopBC, SimulationStatus
from tests.conftest import wait_for_result


def test_cane_drawing_tab_minimal_layout_gating_and_badges(
    window: MainWindow, qapp
) -> None:
    """Tab 7 mirrors Optimization's single-panel layout with zero extra tabs."""
    assert window.tabs.tabText(6) == "Cane Drawing"
    cd = window.cane_drawing_tab

    # No pressure widgets, no inner QTabWidget, no sweep/comparison/export buttons.
    for removed in (
        "PcoreEdit",
        "pcapEdits",
        "rightTabs",
        "addCompareButton",
        "saveCsvButton",
        "saveTxtButton",
        "runSweepButton",
        "sweepCanvas",
        "compareCanvas",
        "comparisonTable",
    ):
        assert not hasattr(cd, removed), f"unexpected widget {removed}"
    assert cd.findChildren(QTabWidget) == []
    assert cd.splitter.widget(1) is cd.viewPanel

    assert cd.sStackEdit.text() == "5"
    assert cd.tensionEdit.text() == "84"
    assert cd.feedSpeedEdit.text() == "4"
    assert cd.viewCombo.count() == len(CANE_AXIAL_VIEWS) == 15
    assert cd.core_bc == ChannelTopBC.OPEN
    assert cd.cap_bc == ChannelTopBC.OPEN
    assert not cd.lCaneEdit.isEnabled()

    # Stateful transitions across all 9 (core_bc, cap_bc) pairs gate L_cane.
    for core_bc in (
        ChannelTopBC.OPEN,
        ChannelTopBC.TOP_BLOCKED,
        ChannelTopBC.BOTH_SEALED,
    ):
        for cap_bc in (
            ChannelTopBC.OPEN,
            ChannelTopBC.TOP_BLOCKED,
            ChannelTopBC.BOTH_SEALED,
        ):
            cd.set_channel_bcs(core_bc, cap_bc)
            assert cd.core_bc == core_bc
            assert cd.cap_bc == cap_bc
            expected_en = ChannelTopBC.TOP_BLOCKED in (core_bc, cap_bc)
            assert cd.lCaneEdit.isEnabled() is expected_en
    cd.set_channel_bcs(ChannelTopBC.OPEN, ChannelTopBC.OPEN)
    assert not cd.lCaneEdit.isEnabled()

    # Live badges are green on default strictly nested 3-ring seed.
    assert cd.stackRatioBadge.is_ok is True
    assert cd.contactBadge.is_ok is True
    assert cd.ringRatioBadges[0].is_ok is True

    # Ring gating: 1 -> 2 -> 3 -> 1.
    assert cd.dstEdits[0].isEnabled()
    assert not cd.dstEdits[1].isEnabled()
    assert not cd.dstEdits[2].isEnabled()
    cd.nestedSpinBox.setValue(2)
    assert cd.dstEdits[1].isEnabled()
    assert cd.nestedBadges[0].isEnabled()
    cd.nestedSpinBox.setValue(3)
    assert cd.dstEdits[2].isEnabled()
    assert cd.nestedBadges[1].isEnabled()
    cd.nestedSpinBox.setValue(1)
    assert not cd.dstEdits[1].isEnabled()

    # Tab 1 furnace edits update Tab 7 pre-run profile safely.
    window.parameter_tab.LfourEdit.setText("0.07")
    qapp.processEvents()
    assert cd.plotCanvas.has_finite_data()


def test_cane_drawing_solve_and_all_views(
    window: MainWindow, qapp
) -> None:
    """Solve Tmax runs off-thread, populates scaling readouts, renders views."""
    cd = window.cane_drawing_tab
    cd.runButton.click()
    res = wait_for_result(qapp, cd, timeout_s=60.0)
    assert res.status == SimulationStatus.SUCCESS
    assert res.ok
    assert cd.kpiTmax.value_text() != "--"
    assert cd.kpiSie.value_text() != "--"
    assert cd.kpiSce[0].value_text() != "--"
    assert cd.pushScalingButton.isEnabled()
    assert cd.viewCombo.currentText() == SCALING_FACTORS_VIEW

    for i in range(cd.viewCombo.count()):
        cd.viewCombo.setCurrentIndex(i)
        view = cd.viewCombo.currentText()
        if view == SCHEMATIC_VIEW:
            assert cd.view_stack.currentIndex() == 1
            assert cd.crossSection._result_unit == "mm"
            cd.crossSection.zmSlider.setValue(500)
            qapp.processEvents()
            assert cd.crossSection.z_label.text() != "z = -- mm"
        else:
            assert cd.view_stack.currentIndex() == 0
            assert cd.plotCanvas.has_finite_data(), f"empty view {view!r}"


def test_cane_drawing_scaling_bridge_and_config_roundtrip(
    make_window, qapp, tmp_path: Path
) -> None:
    """Pull/Push with Cane & Stack leaves Tabs 1-5 untouched and persists."""
    cfg_path = tmp_path / "session.json"
    win = make_window(config_path=cfg_path)
    j_before = (win.jacket_tab.D0Edit.text(), win.jacket_tab.d0Edit.text())
    o_before = (
        win.optimization_tab.tfEdit.text(),
        win.optimization_tab.Dcf1Edit.text(),
        win.optimization_tab.DcoreEdit.text(),
    )

    # Compute a Stage-1 stack in Cane & Stack, pull into Cane Drawing.
    s = win.scaling_tab
    s.stackParamEdit.setText("6")
    s.stackForwardButton.click()
    cd = win.cane_drawing_tab
    cd.pullStackButton.click()
    assert float(cd.sStackEdit.text()) == pytest.approx(6.0)

    # Solve and push scaling back into Cane & Stack.
    cd.runButton.click()
    res = wait_for_result(qapp, cd, timeout_s=60.0)
    assert res.ok
    cd.pushScalingButton.click()
    assert win.tabs.currentWidget() is s
    assert float(s.sieStEdit.text()) == pytest.approx(res.S_ie_st, rel=1e-4)
    assert float(s.scestEdits[0].text()) == pytest.approx(
        res.S_ce_st[0], rel=1e-4
    )

    # Stage-2 fiber tabs remained untouched throughout.
    assert (
        win.jacket_tab.D0Edit.text(), win.jacket_tab.d0Edit.text()
    ) == j_before
    assert (
        win.optimization_tab.tfEdit.text(),
        win.optimization_tab.Dcf1Edit.text(),
        win.optimization_tab.DcoreEdit.text(),
    ) == o_before

    # Config round-trip persists Cane Drawing fields cleanly (and ignores legacy keys).
    cd.set_channel_bcs(ChannelTopBC.TOP_BLOCKED, ChannelTopBC.BOTH_SEALED)
    cd.lCaneEdit.setText("2.5")
    win.save_config(cfg_path)
    win2 = make_window(config_path=cfg_path)
    cd2 = win2.cane_drawing_tab
    assert float(cd2.sStackEdit.text()) == pytest.approx(6.0)
    assert cd2.core_bc == ChannelTopBC.TOP_BLOCKED
    assert cd2.cap_bc == ChannelTopBC.BOTH_SEALED
    assert cd2.lCaneEdit.text() == "2.5"
    assert cd2.lCaneEdit.isEnabled()
    cd2.apply_state({"s_stack": "7.5", "comparison_rows": [{"label": "old"}]})
    assert float(cd2.sStackEdit.text()) == pytest.approx(7.5)


def test_cane_drawing_top_blocked_and_sealed_ui_and_pressure_view(
    window: MainWindow, qapp
) -> None:
    """Solve Top blocked & Both sealed in GUI, check readouts & pressure plot."""
    cd = window.cane_drawing_tab
    cd.set_channel_bcs(ChannelTopBC.TOP_BLOCKED, ChannelTopBC.TOP_BLOCKED)
    cd.lCaneEdit.setText("2")
    assert cd.lCaneEdit.isEnabled()
    cd.runButton.click()
    res_tb = wait_for_result(qapp, cd, timeout_s=60.0)
    assert res_tb.ok
    assert res_tb.P_core_0 > 0.0
    assert res_tb.P_cap_0[0] > res_tb.P_cap_L[0] >= 0.0
    assert cd.kpiPcore0.value_text() != "--"
    assert cd.kpiPcap0[0].value_text() != "--"

    cd.viewCombo.setCurrentText(INTERNAL_PRESSURES_VIEW)
    qapp.processEvents()
    assert cd.plotCanvas.has_finite_data()

    cd.set_channel_bcs(ChannelTopBC.BOTH_SEALED, ChannelTopBC.BOTH_SEALED)
    assert not cd.lCaneEdit.isEnabled()
    cd.set_result(None)
    cd.runButton.click()
    res_bs = wait_for_result(qapp, cd, timeout_s=60.0)
    assert res_bs.ok
    assert res_bs.S_ie_st == pytest.approx(1.0, rel=1e-5)
    assert res_bs.S_ce_st[0] == pytest.approx(1.0, rel=1e-5)
    assert res_bs.P_cap_0[0] > res_bs.P_core_0 > 0.0
    assert cd.kpiPcore0.value_text() != "--"
    assert cd.kpiPcap0[0].value_text() != "--"
