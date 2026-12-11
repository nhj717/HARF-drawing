"""Headless offscreen Qt GUI tests for the dedicated Cane Drawing tab."""

from __future__ import annotations

import time
from pathlib import Path

import pytest

from app.main_window import MainWindow
from app.widgets.plot_canvas import (
    CANE_AXIAL_VIEWS,
    SCALING_FACTORS_VIEW,
    SCHEMATIC_VIEW,
)
from src.models import SimulationStatus
from tests.conftest import wait_for_result


def _wait_for_sweep(qapp, tab, timeout_s: float = 90.0):
    deadline = time.monotonic() + timeout_s
    while tab.sweep_result is None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert tab.sweep_result is not None, "sweep worker never produced a result"
    return tab.sweep_result


def _wait_idle(qapp, tab, timeout_s: float = 10.0) -> None:
    deadline = time.monotonic() + timeout_s
    while tab.is_running() and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    qapp.processEvents()
    assert not tab.is_running(), "worker did not finish in time"


def test_cane_drawing_tab_defaults_gating_and_badges(
    window: MainWindow, qapp
) -> None:
    """Tab 7 loads cleanly, has no pressure edits, and gates 1..3 rings."""
    assert window.tabs.tabText(6) == "Cane Drawing"
    cd = window.cane_drawing_tab
    # Confirm no Pcore / Pcap widgets exist on CaneDrawingTab.
    assert not hasattr(cd, "PcoreEdit")
    assert not hasattr(cd, "pcapEdits")
    assert cd.sStackEdit.text() == "5"
    assert cd.tensionEdit.text() == "84"
    assert cd.feedSpeedEdit.text() == "4"
    assert cd.viewCombo.count() == len(CANE_AXIAL_VIEWS) == 14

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


def test_cane_drawing_solve_views_and_exports(
    window: MainWindow, qapp, tmp_path: Path, monkeypatch
) -> None:
    """Solve Tmax runs off-thread, populates outputs, and renders 14 views."""
    cd = window.cane_drawing_tab
    cd.runButton.click()
    res = wait_for_result(qapp, cd, timeout_s=60.0)
    assert res.status == SimulationStatus.SUCCESS
    assert res.ok
    assert cd.kpiTmax.value_text() != "--"
    assert cd.kpiSie.value_text() != "--"
    assert cd.kpiSce[0].value_text() != "--"
    assert cd.pushScalingButton.isEnabled()
    assert cd.addCompareButton.isEnabled()
    assert cd.viewCombo.currentText() == SCALING_FACTORS_VIEW

    for i in range(cd.viewCombo.count()):
        cd.viewCombo.setCurrentIndex(i)
        view = cd.viewCombo.currentText()
        if view == SCHEMATIC_VIEW:
            assert cd.viewPanel.view_stack.currentIndex() == 1
            assert cd.crossSection._result_unit == "mm"
            cd.crossSection.zmSlider.setValue(500)
            qapp.processEvents()
            assert cd.crossSection.z_label.text() != "z = -- mm"
        else:
            assert cd.viewPanel.view_stack.currentIndex() == 0
            assert cd.plotCanvas.has_finite_data(), f"empty view {view!r}"

    # Export axial CSV.
    out_csv = tmp_path / "cane_axial.csv"
    monkeypatch.setattr(
        "app.widgets.axial_view_panel.QFileDialog.getSaveFileName",
        lambda *_a, **_kw: (str(out_csv), "Results (*.csv)"),
    )
    # _export_axial passes QFileDialog.getSaveFileName explicitly, so patch module ref.
    monkeypatch.setattr(
        "app.tabs.tab_cane_drawing.QFileDialog.getSaveFileName",
        lambda *_a, **_kw: (str(out_csv), "Results (*.csv)"),
    )
    cd.saveCsvButton.click()
    assert out_csv.is_file() and out_csv.stat().st_size > 0


def test_cane_drawing_sweep_and_comparison_workflow(
    window: MainWindow, qapp, tmp_path: Path, monkeypatch
) -> None:
    """1D parameter sweep and multi-structure comparison table/plot work."""
    cd = window.cane_drawing_tab
    # Solve baseline and add to comparison.
    cd.structureLabelEdit.setText("Thin stack 1-ring")
    cd.runButton.click()
    res1 = wait_for_result(qapp, cd, timeout_s=60.0)
    assert res1.ok
    cd.addCompareButton.click()
    assert cd.comparisonTable.rowCount() == 1

    # Modify tension, solve again, add second snapshot.
    _wait_idle(qapp, cd)
    cd.structureLabelEdit.setText("High tension 1-ring")
    cd.tensionEdit.setText("160")
    cd._result = None
    cd.runButton.click()
    res2 = wait_for_result(qapp, cd, timeout_s=60.0)
    assert res2.ok
    cd.addCompareButton.click()
    assert cd.comparisonTable.rowCount() == 2
    assert cd.compareCanvas.has_finite_data()

    # Export comparison CSV.
    cmp_csv = tmp_path / "cmp.csv"
    monkeypatch.setattr(
        "app.tabs.tab_cane_drawing.QFileDialog.getSaveFileName",
        lambda *_a, **_kw: (str(cmp_csv), "CSV files (*.csv)"),
    )
    cd.exportCompareCsvButton.click()
    assert cmp_csv.is_file() and "High tension 1-ring" in cmp_csv.read_text()

    # Run a fast 2-point sweep and inspect all 3 sweep views + CSV export.
    _wait_idle(qapp, cd)
    cd.sweepStartEdit.setText("4")
    cd.sweepStopEdit.setText("6")
    cd.sweepPointsSpin.setValue(2)
    cd.runSweepButton.click()
    sweep = _wait_for_sweep(qapp, cd, timeout_s=90.0)
    assert sweep.ok
    for idx in range(cd.sweepViewCombo.count()):
        cd.sweepViewCombo.setCurrentIndex(idx)
        qapp.processEvents()
        assert cd.sweepCanvas.has_finite_data()

    sw_csv = tmp_path / "sweep.csv"
    monkeypatch.setattr(
        "app.tabs.tab_cane_drawing.QFileDialog.getSaveFileName",
        lambda *_a, **_kw: (str(sw_csv), "CSV files (*.csv)"),
    )
    cd.exportSweepCsvButton.click()
    assert sw_csv.is_file() and sw_csv.stat().st_size > 0

    # Remove row + clear.
    cd.comparisonTable.selectRow(0)
    cd.removeCompareButton.click()
    assert cd.comparisonTable.rowCount() == 1
    cd.clearCompareButton.click()
    assert cd.comparisonTable.rowCount() == 0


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
    cd.addCompareButton.click()
    cd.pushScalingButton.click()
    assert win.tabs.currentWidget() is s
    assert float(s.sieStEdit.text()) == pytest.approx(res.S_ie_st, rel=1e-4)
    assert float(s.scestEdits[0].text()) == pytest.approx(
        res.S_ce_st[0], rel=1e-4
    )

    # Stage-2 fiber tabs remained untouched throughout.
    assert (win.jacket_tab.D0Edit.text(), win.jacket_tab.d0Edit.text()) == j_before
    assert (
        win.optimization_tab.tfEdit.text(),
        win.optimization_tab.Dcf1Edit.text(),
        win.optimization_tab.DcoreEdit.text(),
    ) == o_before

    # Config round-trip persists Cane Drawing inputs + comparison snapshots.
    win.save_config(cfg_path)
    win2 = make_window(config_path=cfg_path)
    cd2 = win2.cane_drawing_tab
    assert float(cd2.sStackEdit.text()) == pytest.approx(6.0)
    assert cd2.comparisonTable.rowCount() == 1
