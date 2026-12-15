"""Headless offscreen Qt GUI tests for the minimal Cane Drawing tab."""

from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtWidgets import QTabWidget

from app.main_window import MainWindow
from app.widgets.plot_canvas import (
    CANE_AXIAL_VIEWS,
    FLOW_3D_DIAGNOSTICS_VIEW,
    SCALING_FACTORS_VIEW,
    SCHEMATIC_VIEW,
    TEMPERATURE_VIEW,
)
from src.models import SimulationStatus
from tests.conftest import wait_for_result


def test_cane_drawing_tab_minimal_layout_gating_and_badges(
    window: MainWindow, qapp
) -> None:
    """Tab 7 mirrors Optimization's single-panel layout with 3D toggle."""
    assert window.tabs.tabText(6) == "Cane Drawing"
    cd = window.cane_drawing_tab

    # No pressure/blocked-BC widgets, no inner QTabWidget, no sweep/comparison.
    for removed in (
        "PcoreEdit",
        "pcapEdits",
        "coreBcCombo",
        "capBcCombo",
        "lCaneEdit",
        "kpiPcore0",
        "kpiPcap0",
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
    assert cd.enable_3d_compensation is True

    # Stateful 3D toggle: True -> False -> True
    cd.enable3dCheck.setChecked(False)
    assert cd.enable_3d_compensation is False
    assert cd.to_draw_inputs().enable_3d_compensation is False
    cd.enable3dCheck.setChecked(True)
    assert cd.enable_3d_compensation is True
    assert cd.to_draw_inputs().enable_3d_compensation is True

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
    assert cd.kpiEll[1].isEnabled()
    cd.nestedSpinBox.setValue(3)
    assert cd.dstEdits[2].isEnabled()
    assert cd.nestedBadges[1].isEnabled()
    assert cd.kpiEll[2].isEnabled()
    cd.nestedSpinBox.setValue(1)
    assert not cd.dstEdits[1].isEnabled()
    assert not cd.kpiEll[1].isEnabled()

    # Tab 1 furnace edits update Tab 7 pre-run profile safely.
    window.parameter_tab.LfourEdit.setText("0.07")
    qapp.processEvents()
    assert cd.plotCanvas.has_finite_data()


def test_cane_drawing_3d_and_1d_solve_and_all_views(
    window: MainWindow, qapp
) -> None:
    """Solve Tmax in 3D and 1D modes, populate diagnostics, render all views."""
    cd = window.cane_drawing_tab
    cd.enable3dCheck.setChecked(True)
    cd.runButton.click()
    res_3d = wait_for_result(qapp, cd, timeout_s=60.0)
    assert res_3d.status == SimulationStatus.SUCCESS
    assert res_3d.ok
    assert res_3d.enable_3d_compensation is True
    assert res_3d.dT_cap_neck_K[0] < 0.0
    assert res_3d.ellipticity[0] > 1.0
    assert cd.kpiTmax.value_text() != "--"
    assert cd.kpiSie.value_text() != "--"
    assert cd.kpiEps.value_text() != "--"
    assert cd.kpiDtCap1.value_text() != "--"
    assert cd.kpiSce[0].value_text() != "--"
    assert cd.kpiEll[0].value_text() != "--"
    assert cd.pushScalingButton.isEnabled()
    assert cd.viewCombo.currentText() == SCALING_FACTORS_VIEW

    # Cycle through every view (including 3-subplot 3D diagnostics + switch back)
    for i in range(cd.viewCombo.count()):
        cd.viewCombo.setCurrentIndex(i)
        qapp.processEvents()
        view = cd.viewCombo.currentText()
        if view == SCHEMATIC_VIEW:
            assert cd.view_stack.currentIndex() == 1
            assert cd.crossSection._result_unit == "mm"
            cd.crossSection.zmSlider.setValue(1000)
            qapp.processEvents()
            assert cd.crossSection.z_label.text() != "z = -- mm"
        elif view == FLOW_3D_DIAGNOSTICS_VIEW:
            assert cd.view_stack.currentIndex() == 0
            assert len(cd.plotCanvas.figure.axes) == 3
            assert cd.plotCanvas.has_finite_data()
        else:
            assert cd.view_stack.currentIndex() == 0
            assert len(cd.plotCanvas.figure.axes) == 1
            assert cd.plotCanvas.has_finite_data(), f"empty view {view!r}"

    # Verify Temperature view overlays jacket + furnace + capillary curves.
    cd.viewCombo.setCurrentText(TEMPERATURE_VIEW)
    qapp.processEvents()
    assert len(cd.plotCanvas.ax.get_lines()) >= 3

    # Switch to 1D slender mode and verify clean re-solve (e1 == 1.0, dT == 0).
    cd.enable3dCheck.setChecked(False)
    cd.set_result(None)
    cd.runButton.click()
    res_1d = wait_for_result(qapp, cd, timeout_s=60.0)
    assert res_1d.ok
    assert res_1d.enable_3d_compensation is False
    assert res_1d.ellipticity[0] == pytest.approx(1.0)
    assert res_3d.Tmax_C > res_1d.Tmax_C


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

    # Solve in 1D mode (fast) and push scaling back into Cane & Stack.
    cd.enable3dCheck.setChecked(False)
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

    # Config round-trip persists enable_3d and silently ignores legacy BC keys.
    win.save_config(cfg_path)
    win2 = make_window(config_path=cfg_path)
    cd2 = win2.cane_drawing_tab
    assert float(cd2.sStackEdit.text()) == pytest.approx(6.0)
    assert cd2.enable_3d_compensation is False
    cd2.apply_state(
        {
            "s_stack": "7.5",
            "enable_3d": True,
            "core_bc": "top_blocked",
            "cap_bc": "both_sealed",
            "l_cane": "2.5",
            "comparison_rows": [{"label": "old"}],
        }
    )
    assert float(cd2.sStackEdit.text()) == pytest.approx(7.5)
    assert cd2.enable_3d_compensation is True
