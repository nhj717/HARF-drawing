"""Headless offscreen Qt GUI tests for the 6-tab workstation (core Tabs 1-5).

Run with ``QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui.py``.
"""

from __future__ import annotations

import json
import re
import time
import urllib.request
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QLocale, Qt
from PySide6.QtGui import QAction, QDoubleValidator
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDoubleSpinBox,
    QMenu,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app import updater
from app.dialogs.update_dialog import UpdateDialog
from app.main import main
from app.main_window import MainWindow
from app.theme import build_cyberpunk_qss, mono_font_family
from app.widgets.cross_section_canvas import compute_capillary_centers
from app.widgets.no_wheel import install_no_wheel_filter
from app.widgets.plot_canvas import (
    SCHEMATIC_VIEW,
    TEMPERATURE_VIEW,
    TENSION_VIEW,
)
from app.widgets.validators import make_double_edit
from app.workers import OptimizationWorker, SimulationWorker
from src.io_utils import read_results_table
from src.models import (
    DEFAULT_RHO,
    OptimizationInputs,
    OptimizationResult,
    SimulationResult,
    SimulationStatus,
    default_optimization_inputs,
    default_simulation_inputs,
    m_per_s_to_m_per_min,
    mbar_to_pa,
    um_to_m,
)
from src.solvers import run_direct_simulation, run_optimization
from tests.conftest import cleanup_widget, wait_for_result, wheel_event

# ---------------------------------------------------------------------------
# A1: tabs, defaults, dynamic rings, badges, formulas
# ---------------------------------------------------------------------------


def test_all_tabs_instantiated(window: MainWindow) -> None:
    labels = [
        window.tabs.tabText(i) for i in range(window.tabs.count())
    ]
    assert labels == [
        "Parameters", "Jacket", "Capillaries", "Direct computation",
        "Optimization", "Cane & Stack", "Cane Drawing",
    ]
    assert window.windowTitle() == "HARF Drawing Simulation Workstation"


def test_exact_v15_defaults(window: MainWindow) -> None:
    p, j, c, d, o = (
        window.parameter_tab, window.jacket_tab, window.capillaries_tab,
        window.direct_tab, window.optimization_tab,
    )
    assert p.drawTensionEdit.text() == "84"
    assert p.feedSpeedEdit.text() == "4"
    assert p.lengthEdit.text() == "0.1"
    assert p.textEdit.text() == "20"
    assert p.dT0Edit.text() == "500"
    assert p.LfourEdit.text() == "0.065"
    assert j.D0Edit.text() == "8.3556"
    assert j.d0Edit.text() == "2.4"
    assert c.ncapSpinBox.value() == 2
    assert d.TmaxEdit.text() == "1806.9"
    assert d.PcoreEdit.text() == "15.6"
    assert d.pcapEdits[0].text() == "63.4"
    assert o.tfEdit.text() == "3.5"
    assert o.Dcf1Edit.text() == "110"
    assert o.DcoreEdit.text() == "156"
    assert o.tmaxMinEdit.text() == "1750"
    assert o.tmaxMaxEdit.text() == "1850"
    assert o.pcoreMinEdit.text() == "10"
    assert o.pcoreMaxEdit.text() == "20"
    assert o.pcapMinEdits[0].text() == "50"
    assert o.pcapMaxEdits[0].text() == "150"
    assert o.pcapMinEdits[1].text() == "50"
    assert o.pcapMaxEdits[2].text() == "150"


def test_build_inputs_matches_defaults(window: MainWindow) -> None:
    inputs = window.build_inputs()
    reference = default_simulation_inputs(nb_nested=1)
    assert inputs.r0 == pytest.approx(reference.r0)
    assert inputs.R0 == pytest.approx(reference.R0)
    assert inputs.rings[0].Rc0 == pytest.approx(reference.rings[0].Rc0)
    assert inputs.rings[0].rc0 == pytest.approx(reference.rings[0].rc0)
    assert inputs.w0 == pytest.approx(reference.w0)
    assert inputs.tension == pytest.approx(reference.tension)
    assert inputs.L == pytest.approx(reference.L)
    assert inputs.Lfour == pytest.approx(reference.Lfour)
    assert inputs.Tmax_C == pytest.approx(reference.Tmax_C)
    assert inputs.Pcore == pytest.approx(reference.Pcore)
    assert inputs.Pcap == pytest.approx(reference.Pcap)
    assert inputs.n_capillaries == reference.n_capillaries
    assert inputs.furnace_profile_expr == reference.furnace_profile_expr
    assert inputs.viscosity_expr == reference.viscosity_expr


def test_nested_ring_dynamic_toggle(window: MainWindow) -> None:
    c = window.capillaries_tab
    assert c.ring_boxes[0].isEnabled()
    assert not c.ring_boxes[1].isEnabled()
    assert not c.ring_boxes[2].isEnabled()
    c.nestedSpinBox.setValue(2)
    assert c.ring_boxes[1].isEnabled()
    assert not c.ring_boxes[2].isEnabled()
    assert window.build_inputs().nb_nested == 2
    c.nestedSpinBox.setValue(3)
    assert all(box.isEnabled() for box in c.ring_boxes)
    assert window.build_inputs().nb_nested == 3
    c.nestedSpinBox.setValue(1)
    assert c.ring_boxes[0].isEnabled()
    assert not c.ring_boxes[2].isEnabled()


def test_geometry_and_contact_badges(window: MainWindow) -> None:
    j, c = window.jacket_tab, window.capillaries_tab
    # Default d0/D0 = 2.4/8.3556 < 1 -> green.
    assert j.dRatioBadge.is_ok is True
    j.d0Edit.setText("10")
    assert j.dRatioBadge.is_ok is False
    j.d0Edit.setText("2.4")
    # Default ring ratios are nested -> green.
    assert c.ratioBadges[0].is_ok is True
    assert c.ratioBadges[1].is_ok is True
    # Default Rc01 = 0.24 mm < Rcontact = r0/2 = 0.6 mm -> green.
    assert c.contactBadge.is_ok is True
    c.dcEdits[0].setText("2.4")  # Rc01 = 1.2 mm > 0.6 mm -> red
    assert c.contactBadge.is_ok is False
    c.dcEdits[0].setText("0.48")
    # Nested badge Dc02/dc01 turns red when ring 2 exceeds ring 1 bore.
    c.nestedSpinBox.setValue(2)
    c.dccEdits[0].setText("0.1")  # dc01 = 0.05 mm
    c.dcEdits[1].setText("0.4")   # Dc02 = 0.2 mm > 0.05 mm
    assert c.nestedBadges[0].is_ok is False


def test_live_formula_validation_styling(window: MainWindow) -> None:
    j = window.jacket_tab
    assert j.viscosityEdit.property("formula_valid") is True
    j.viscosityEdit.setText("10^(-7.946)*exp(66337/T")
    assert j.viscosityEdit.property("formula_valid") is False
    assert "background" in j.viscosityEdit.styleSheet()
    j.gammaEdit.setText("__import__('os')")
    assert j.gammaEdit.property("formula_valid") is False
    j.viscosityEdit.setText("10^(-7.946)*exp(66337/T)")
    assert j.viscosityEdit.property("formula_valid") is True


def test_invalid_formula_run_is_graceful(window: MainWindow, qapp) -> None:
    window.jacket_tab.viscosityEdit.setText("not a formula ((")
    window.direct_tab.runButton.click()
    result = wait_for_result(qapp, window.direct_tab)
    assert result.status == SimulationStatus.INPUT_ERROR
    assert window.direct_tab.banner_visible()
    assert "Invalid" in window.direct_tab.diag_banner.text()
    assert result.finite()


# ---------------------------------------------------------------------------
# A2: 12 plot views, cursor readout, zmSlider, partial trajectories
# ---------------------------------------------------------------------------


def test_all_plot_views_render(window: MainWindow, success_result) -> None:
    d = window.direct_tab
    d.set_result(success_result)
    assert not d.banner_visible()
    combo = d.viewCombo
    for i in range(combo.count()):
        combo.setCurrentIndex(i)
        view = combo.currentText()
        if view == SCHEMATIC_VIEW:
            assert d.view_stack.currentIndex() == 1
            assert d.crossSection.z_label.text() != "z = -- mm"
        else:
            assert d.view_stack.currentIndex() == 0
            assert d.plotCanvas.has_finite_data(), f"view {view!r} empty"
    assert combo.count() == 12


def test_cursor_readout_live(window: MainWindow, success_result) -> None:
    d = window.direct_tab
    d.viewCombo.setCurrentIndex(1)  # jacket diameter D
    d.plotCanvas.draw_axial_view(success_result, d.viewCombo.currentText())
    event = SimpleNamespace(
        inaxes=d.plotCanvas.ax, xdata=42.0, ydata=8.2
    )
    d.plotCanvas._on_motion(event)
    assert "42" in d.plotCanvas.cursor_label.text()
    assert "8.2" in d.plotCanvas.cursor_label.text()
    outside = SimpleNamespace(inaxes=None, xdata=None, ydata=None)
    d.plotCanvas._on_motion(outside)  # must not raise


def test_zmslider_updates_cross_section(
    window: MainWindow, success_result, qapp
) -> None:
    d = window.direct_tab
    d.set_result(success_result)
    d.viewCombo.setCurrentText(SCHEMATIC_VIEW)
    xs = d.crossSection
    z_end_mm = success_result.z_end * 1e3
    xs.zmSlider.setValue(0)
    text0 = xs.z_label.text()
    assert text0 == "z = 0.00 mm"
    xs.zmSlider.setValue(500)
    qapp.processEvents()
    assert xs.z_label.text() != text0
    xs.zmSlider.setValue(1000)
    qapp.processEvents()
    z_mm = float(xs.z_label.text().split("=")[1].replace("mm", "").strip())
    assert z_mm == pytest.approx(z_end_mm, abs=0.5)
    assert xs.zmSlider.maximum() == 1000


def test_partial_failure_trajectory_and_banner(window: MainWindow) -> None:
    d = window.direct_tab
    bad = default_simulation_inputs().with_process(Pcore=1e6)
    result = run_direct_simulation(bad)
    assert result.status != SimulationStatus.SUCCESS
    assert 0.0 < result.z_end < result.inputs.L
    d.set_result(result)
    assert d.banner_visible()
    text = d.diag_banner.text()
    assert "z =" in text and "mm" in text
    assert "Advice" in text
    # Partial curves still render in every axial view.
    d.viewCombo.setCurrentIndex(1)
    assert d.plotCanvas.has_finite_data()
    d.viewCombo.setCurrentText(SCHEMATIC_VIEW)
    z_mm = float(
        d.crossSection.z_label.text().split("=")[1].replace("mm", "").strip()
    )
    assert 0.0 <= z_mm <= result.z_end * 1e3 + 1e-6


def test_post_run_contact_badges(window: MainWindow, success_result) -> None:
    d = window.direct_tab
    d.set_result(success_result)
    assert d.maxContactBadge.is_ok is True
    assert d.maxContactBadge.ratio is not None


def test_jacket_property_preview(window: MainWindow) -> None:
    j = window.jacket_tab
    j.propertyCombo.setCurrentText("Viscosity")
    assert j.plotCanvas.has_finite_data()
    # Multi-curve overlay: cyan Jacket + pink Cap #1.
    assert len(j.plotCanvas.ax.get_lines()) == 2
    j.viscosityEdit.setText("bad((")
    # Only the (still valid) Cap #1 curve remains.
    assert len(j.plotCanvas.ax.get_lines()) == 1
    j.viscosityEdit.setText("10^(-7.946)*exp(66337/T)")
    assert len(j.plotCanvas.ax.get_lines()) == 2
    # Single-curve property with a broken formula -> empty axes.
    j.propertyCombo.setCurrentText("Volumic mass")
    j.rhoEdit.setText("bad((")
    assert not j.plotCanvas.has_finite_data()
    j.rhoEdit.setText(DEFAULT_RHO)
    assert j.plotCanvas.has_finite_data()


def test_furnace_profile_preview(window: MainWindow) -> None:
    p = window.parameter_tab
    p.refresh_furnace_profile()
    assert p.plotCanvas.has_finite_data()
    assert p.plotCanvas.ax.get_xlabel() == "z (m)"
    assert p.plotCanvas.ax.get_xlim()[1] == pytest.approx(0.065)


# ---------------------------------------------------------------------------
# A1+: Cyberpunk Neon theme, live startup plots, cross-tab refresh
# ---------------------------------------------------------------------------


def test_cyberpunk_theme_applied(window: MainWindow) -> None:
    from matplotlib.colors import to_hex

    from app.theme import BG_DARK, CYAN, SURFACE_LOWEST

    qss = window.styleSheet()
    assert BG_DARK in qss
    assert CYAN in qss
    canvas = window.jacket_tab.plotCanvas
    assert to_hex(canvas.figure.patch.get_facecolor()) == BG_DARK
    assert to_hex(canvas.ax.get_facecolor()) == SURFACE_LOWEST
    for spine in canvas.ax.spines.values():
        assert to_hex(spine.get_edgecolor()) != "#000000"


def test_all_tabs_startup_live_plots(window: MainWindow) -> None:
    p = window.parameter_tab
    j = window.jacket_tab
    c = window.capillaries_tab
    d = window.direct_tab
    o = window.optimization_tab
    # Tab 1: normalized furnace profile on [0, Lfour].
    assert p.plotCanvas.has_finite_data()
    assert p.plotCanvas.ax.get_xlim()[1] == pytest.approx(0.065)
    # Tabs 2 + 3: material curves over [250, 2500] K, 250 K ticks.
    for tab in (j, c):
        assert tab.plotCanvas.has_finite_data()
        ax = tab.plotCanvas.ax
        expected = [float(t) for t in np.arange(250.0, 2501.0, 250.0)]
        assert [float(t) for t in ax.get_xticks()] == expected
        assert ax.get_xlim() == (250.0, 2500.0)
    # Tabs 4 + 5: pre-run furnace temperature profile by default.
    assert d.viewCombo.currentText() == TEMPERATURE_VIEW
    assert d.plotCanvas.has_finite_data()
    assert d.plotCanvas.ax.get_title() == "Furnace temperature profile"
    assert o.viewCombo.currentText() == TEMPERATURE_VIEW
    assert o.plotCanvas.has_finite_data()
    assert o.plotCanvas.ax.get_title() == "Furnace temperature profile"


def test_cross_tab_live_refresh(window: MainWindow) -> None:
    j = window.jacket_tab
    j.propertyCombo.setCurrentText("Viscosity")
    assert len(j.plotCanvas.ax.get_lines()) == 2  # Jacket + Cap #1
    # Nnested change adds a Cap #2 curve on the Jacket preview.
    window.capillaries_tab.nestedSpinBox.setValue(2)
    assert len(j.plotCanvas.ax.get_lines()) == 3
    # Lfour edit rescales the ParameterTab furnace profile.
    p = window.parameter_tab
    assert p.plotCanvas.ax.get_xlim()[1] == pytest.approx(0.065)
    p.LfourEdit.setText("0.05")
    assert p.plotCanvas.ax.get_xlim()[1] == pytest.approx(0.05)
    # Tmax edit rescales the DirectTab pre-run profile.
    d = window.direct_tab
    ys = d.plotCanvas.ax.get_lines()[0].get_ydata()
    assert float(np.max(ys)) == pytest.approx(1806.9, abs=1.0)
    d.TmaxEdit.setText("2000")
    ys = d.plotCanvas.ax.get_lines()[0].get_ydata()
    assert float(np.max(ys)) == pytest.approx(2000.0, abs=1.0)
    # Optimization pre-run profile follows too.
    o = window.optimization_tab
    ys = o.plotCanvas.ax.get_lines()[0].get_ydata()
    assert float(np.max(ys)) == pytest.approx(2000.0, abs=1.0)


# ---------------------------------------------------------------------------
# A2+: post-run KPI readouts, draw tension in g, optimization views
# ---------------------------------------------------------------------------


def test_direct_post_run_kpi_readouts(
    window: MainWindow, success_result: SimulationResult
) -> None:
    d = window.direct_tab
    d.set_result(success_result)
    assert d.finalOutputBox.isVisibleTo(d)
    g = float(success_result.inputs.g)
    assert float(d.kpiVf.value_text()) == pytest.approx(
        success_result.w[-1] * 60.0, rel=1e-3
    )
    assert float(d.kpiDf.value_text()) == pytest.approx(
        2.0 * success_result.R[-1] * 1e6, rel=1e-3
    )
    assert float(d.kpiDfBore.value_text()) == pytest.approx(
        2.0 * success_result.r[-1] * 1e6, rel=1e-3
    )
    assert float(d.kpiDcore.value_text()) == pytest.approx(
        success_result.D_core[-1] * 1e6, rel=1e-3
    )
    assert float(d.kpiDcf.value_text()) == pytest.approx(
        2.0 * success_result.Rc[0][-1] * 1e6, rel=1e-3
    )
    assert float(d.kpiTf.value_text()) == pytest.approx(
        (success_result.Rc[0][-1] - success_result.rc[0][-1]) * 1e6,
        rel=1e-3,
    )
    assert d.finalContactBadge.ratio is not None
    assert d.ringRatioBadges[0].ratio is not None
    # Draw tension is plotted in grams.
    d.viewCombo.setCurrentText(TENSION_VIEW)
    assert d.plotCanvas.has_finite_data()
    assert d.plotCanvas.ax.get_ylabel() == "Draw tension (g)"
    line = d.plotCanvas.ax.get_lines()[0]
    assert line.get_ydata()[-1] == pytest.approx(
        success_result.tau[-1] / g * 1000.0, rel=1e-6
    )
    # A failed run keeps the always-visible panel with placeholders.
    bad = run_direct_simulation(
        default_simulation_inputs().with_process(Pcore=1e6)
    )
    d.set_result(bad)
    assert d.finalOutputBox.isVisibleTo(d)
    assert d.kpiVf.value_text() == "--"
    assert d.finalContactBadge.ratio is None


def test_optimization_views_and_zmslider2(
    window: MainWindow, success_result: SimulationResult
) -> None:
    o = window.optimization_tab
    assert o.viewCombo.count() == 12
    assert o.viewCombo.currentText() == TEMPERATURE_VIEW
    solution = OptimizationResult(
        status=SimulationStatus.SUCCESS,
        targets=None,
        Tmax_C=1806.9,
        Pcore=1560.0,
        Pcap=(6340.0,),
        result=success_result,
        cost=0.0,
    )
    o.set_solution(solution)
    assert o.plotCanvas.has_finite_data()
    for i in range(o.viewCombo.count()):
        o.viewCombo.setCurrentIndex(i)
        view = o.viewCombo.currentText()
        if view == SCHEMATIC_VIEW:
            assert o.view_stack.currentIndex() == 1
            assert o.crossSection.z_label.text() != "z = -- mm"
        else:
            assert o.view_stack.currentIndex() == 0
            assert o.plotCanvas.has_finite_data(), f"view {view!r} empty"
    assert o.zmSlider_2 is o.crossSection.zmSlider
    o.viewCombo.setCurrentText(SCHEMATIC_VIEW)
    o.zmSlider_2.setValue(1000)
    assert o.crossSection.z_label.text() != "z = -- mm"


def test_optimization_per_ring_pcap_windows(window: MainWindow) -> None:
    o = window.optimization_tab
    assert o.pcapMinEdits[0].isEnabled()
    assert not o.pcapMinEdits[1].isEnabled()
    assert not o.pcapMaxEdits[2].isEnabled()
    o.pcapMinEdits[1].setText("80")
    o.pcapMaxEdits[1].setText("200")
    o.pcapMinEdits[2].setText("120")
    o.pcapMaxEdits[2].setText("300")
    window.capillaries_tab.nestedSpinBox.setValue(3)
    assert o.pcapMinEdits[1].isEnabled()
    assert o.pcapMaxEdits[2].isEnabled()
    opt = o.to_inputs(3)
    assert opt.Pcap_min == (
        mbar_to_pa(50.0), mbar_to_pa(80.0), mbar_to_pa(120.0),
    )
    assert opt.Pcap_max[2] == pytest.approx(mbar_to_pa(300.0))
    window.capillaries_tab.nestedSpinBox.setValue(1)
    assert not o.pcapMinEdits[2].isEnabled()
    assert len(o.to_inputs(1).Pcap_min) == 1


def test_optimization_live_kpi_preview(window: MainWindow) -> None:
    o = window.optimization_tab
    assert o.kpiVf.value_text() != "--"
    assert o.boreRatioBadge.ratio is not None
    assert o.contactBadge.ratio is not None
    # Impossible targets flag the warning banner and clear the cards.
    o.tfEdit.setText("200")
    assert o.warn_banner.isVisibleTo(o)
    assert o.kpiVf.value_text() == "--"
    o.tfEdit.setText("3.5")
    assert not o.warn_banner.isVisibleTo(o)
    assert o.kpiVf.value_text() != "--"


# ---------------------------------------------------------------------------
# A3: workers, cancellation, apply-to-direct
# ---------------------------------------------------------------------------


def test_simulation_worker_runs_async(qapp, window: MainWindow) -> None:
    inputs = window.build_inputs()
    worker = SimulationWorker(inputs)
    results: list = []
    worker.result_ready.connect(results.append)
    t0 = time.perf_counter()
    worker.start()
    deadline = time.perf_counter() + 60.0
    while not results and time.perf_counter() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    worker.wait(5000)
    assert results, "SimulationWorker never emitted a result"
    result = results[0]
    assert result.status == SimulationStatus.SUCCESS
    assert result.finite()
    assert time.perf_counter() - t0 < 60.0


def test_simulation_worker_cancel_within_half_second(qapp) -> None:
    worker = SimulationWorker(default_simulation_inputs())
    results: list = []
    worker.result_ready.connect(results.append)
    worker.start()
    time.sleep(0.05)
    t0 = time.perf_counter()
    worker.cancel()
    finished = worker.wait(5000)
    elapsed = time.perf_counter() - t0
    assert finished, "worker did not finish after cancel"
    assert elapsed < 0.5, f"cancel took {elapsed:.3f} s"
    if results:
        assert results[0].status == SimulationStatus.CANCELLED


def test_optimization_worker_cancel_within_half_second(qapp) -> None:
    worker = OptimizationWorker(
        default_simulation_inputs(), default_optimization_inputs()
    )
    worker.start()
    time.sleep(0.05)
    t0 = time.perf_counter()
    worker.cancel()
    assert worker.wait(10000), "optimization worker did not finish"
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.5, f"cancel took {elapsed:.3f} s"


def test_run_direct_button_async(qapp, window: MainWindow) -> None:
    window.direct_tab.runButton.click()
    result = wait_for_result(qapp, window.direct_tab)
    assert result.ok
    assert window.direct_tab.result is result
    assert not window.direct_tab.is_running()


def test_apply_to_direct_computation(qapp, window: MainWindow) -> None:
    o, d = window.optimization_tab, window.direct_tab
    solution = OptimizationResult(
        status=SimulationStatus.SUCCESS,
        targets=None,
        Tmax_C=1810.25,
        Pcore=1637.9,
        Pcap=(6422.9, 7100.0, 7300.0),
    )
    o.set_solution(solution)
    assert o.applyButton.isEnabled()
    o.applyButton.click()
    qapp.processEvents()
    assert d.TmaxEdit.text() == "1810.25"
    assert float(d.PcoreEdit.text()) == pytest.approx(16.379, abs=1e-3)
    assert float(d.pcapEdits[0].text()) == pytest.approx(64.229, abs=1e-3)
    assert float(d.pcapEdits[1].text()) == pytest.approx(71.0, abs=1e-3)
    assert float(d.pcapEdits[2].text()) == pytest.approx(73.0, abs=1e-3)
    assert window.tabs.currentWidget() is d


def test_derived_target_preview_and_warning(window: MainWindow) -> None:
    o = window.optimization_tab
    o.update_preview()
    text = o.preview_label.text()
    assert "wf" in text and "Rcf1" in text
    o.tfEdit.setText("200")  # tf > Rcf -> impossible targets
    o.update_preview()
    assert o.warn_banner.isVisibleTo(o)
    assert not o.applyButton.isEnabled()
    o.tfEdit.setText("3.5")


def test_optimization_failure_banner(window: MainWindow) -> None:
    o = window.optimization_tab
    bad = OptimizationInputs(
        tf=um_to_m(200.0),  # impossible: tf >> Dcf1
        Dcf1=um_to_m(110.0),
        Dcore=um_to_m(156.0),
    )
    result = run_optimization(default_simulation_inputs(), bad)
    assert result.status == SimulationStatus.INFEASIBLE
    o.set_solution(result)
    assert o.warn_banner.isVisibleTo(o)
    assert not o.applyButton.isEnabled()


def test_optimization_infeasible_displays_last_iteration_params(
    window: MainWindow,
) -> None:
    """Post-iteration INFEASIBLE shows the last-iteration parameters."""
    o = window.optimization_tab
    window.capillaries_tab.nestedSpinBox.setValue(3)
    partial = OptimizationResult(
        status=SimulationStatus.INFEASIBLE,
        targets=None,
        Tmax_C=1806.9,
        Pcore=1560.0,
        Pcap=(6340.0,),
        DeltaP=(4780.0,),
        message="Ring 2: no pressure difference inside the window.",
    )
    o.set_solution(partial)
    assert o.solved_box.title() == "Solved parameters (last iteration)"
    assert o.solvedTmaxLabel.text() == "Tmax = 1806.9 C"
    assert o.solvedPcoreLabel.text() == "Pcore = 15.6 mbar"
    assert o.solvedPcapLabels[0].text() == "Pcap1 = 63.4 mbar"
    assert o.solvedPcapLabels[1].text() == "Pcap2 = --"
    assert not o.applyButton.isEnabled()
    assert o.warn_banner.isVisibleTo(o)
    assert o.solvedMaxContactBadge.ratio is None

    # Pre-iteration INFEASIBLE (TargetError) keeps the plain title.
    bad = run_optimization(
        default_simulation_inputs(),
        OptimizationInputs(
            tf=um_to_m(200.0),  # impossible: tf >> Dcf1
            Dcf1=um_to_m(110.0),
            Dcore=um_to_m(156.0),
        ),
    )
    assert bad.status == SimulationStatus.INFEASIBLE
    assert bad.has_parameters is False
    o.set_solution(bad)
    assert o.solved_box.title() == "Solved parameters"
    assert o.solvedTmaxLabel.text() == "Tmax = --"
    assert o.solvedPcoreLabel.text() == "Pcore = --"
    assert o.solvedPcapLabels[0].text() == "Pcap1 = --"

    # A subsequent SUCCESS restores the plain title.
    o.set_solution(OptimizationResult(
        status=SimulationStatus.SUCCESS,
        targets=None,
        Tmax_C=1806.9,
        Pcore=1560.0,
        Pcap=(6340.0, 7100.0, 7300.0),
        cost=0.0,
    ))
    assert o.solved_box.title() == "Solved parameters"
    assert o.solvedTmaxLabel.text() == "Tmax = 1806.9 C"
    assert o.solvedPcapLabels[2].text() == "Pcap3 = 73 mbar"


# ---------------------------------------------------------------------------
# A4: JSON / CSV / TXT round-trips, entry point
# ---------------------------------------------------------------------------


def test_config_json_round_trip(window: MainWindow, tmp_path) -> None:
    path = tmp_path / "config.json"
    window.direct_tab.TmaxEdit.setText("1799.5")
    window.capillaries_tab.nestedSpinBox.setValue(2)
    window.save_config(path)
    payload = json.loads(path.read_text())
    assert payload["simulation"]["Tmax_C"] == pytest.approx(1799.5)
    assert len(payload["simulation"]["rings"]) == 2
    # Change the GUI, then load back.
    window.direct_tab.TmaxEdit.setText("1234")
    window.capillaries_tab.nestedSpinBox.setValue(1)
    window.load_config(path)
    assert window.direct_tab.TmaxEdit.text() == "1799.5"
    assert window.capillaries_tab.nestedSpinBox.value() == 2


def test_config_dialog_round_trip(
    window: MainWindow, tmp_path, monkeypatch
) -> None:
    import app.main_window as mw

    path = str(tmp_path / "dialog_config.json")
    monkeypatch.setattr(
        mw.QFileDialog, "getSaveFileName",
        staticmethod(lambda *a, **k: (path, "HARF config (*.json)")),
    )
    monkeypatch.setattr(
        mw.QFileDialog, "getOpenFileName",
        staticmethod(lambda *a, **k: (path, "HARF config (*.json)")),
    )
    window.direct_tab.PcoreEdit.setText("17.3")
    window.save_action.trigger()
    window.direct_tab.PcoreEdit.setText("1.0")
    window.load_action.trigger()
    assert window.direct_tab.PcoreEdit.text() == "17.3"


def test_export_csv_txt_via_dialog(
    window: MainWindow, tmp_path, monkeypatch, success_result
) -> None:
    import app.tabs.tab_direct as td

    csv_path = str(tmp_path / "out.csv")
    txt_path = str(tmp_path / "out.txt")

    def fake_save(parent, title, default, flt):
        return (csv_path if default.endswith(".csv") else txt_path, flt)

    monkeypatch.setattr(
        td.QFileDialog, "getSaveFileName", staticmethod(fake_save)
    )
    window.direct_tab.set_result(success_result)
    window.direct_tab.saveCsvButton.click()
    window.direct_tab.saveTxtButton.click()
    meta, names, cols = read_results_table(csv_path)
    assert "z_m" in names and "D_um" in names
    assert len(cols["z_m"]) == len(success_result.z)
    assert meta["status"] == "success"
    _meta2, names2, cols2 = read_results_table(txt_path)
    assert names2 == names
    assert len(cols2["z_m"]) == len(cols["z_m"])


def test_export_without_result_is_graceful(window: MainWindow) -> None:
    window.direct_tab._result = None
    window.direct_tab.saveCsvButton.click()
    assert "Nothing to export" in window.direct_tab.status_text()


def test_close_event_autosaves_config(
    qapp, tmp_path, make_window
) -> None:
    path = tmp_path / "autosave.json"
    win = make_window(config_path=path)
    win.direct_tab.TmaxEdit.setText("1800.4")
    cleanup_widget(qapp, win)
    payload = json.loads(path.read_text())
    assert payload["simulation"]["Tmax_C"] == pytest.approx(1800.4)
    # Loading that config restores the values.
    win2 = make_window(config_path=path)
    assert win2.direct_tab.TmaxEdit.text() == "1800.4"
    cleanup_widget(qapp, win2)


def test_main_help_exits_cleanly(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "harf-drawing" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# A5: oven thermal profile regressions (units, validators, view gating,
# layout stretch) — deep offscreen pixel & keystroke audit fixes.
# ---------------------------------------------------------------------------


def _oven_curve(ax):
    """The rendered oven curve line (long, finite) of ``ax``."""
    lines = [
        line for line in ax.get_lines()
        if len(line.get_xdata()) > 200
        and np.isfinite(line.get_xdata()).all()
        and np.isfinite(line.get_ydata()).all()
    ]
    assert lines, "no oven curve rendered on the axes"
    return lines[0]


def _assert_curve_in_bounds(ax) -> None:
    """All points inside ``xlim`` (inclusive) and strictly inside ``ylim``."""
    line = _oven_curve(ax)
    x, y = line.get_xdata(), line.get_ydata()
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    assert x0 <= x.min() < x.max() <= x1, "xdata escapes xlim"
    assert y0 < y.min() and y.max() < y1, "ydata not strictly inside ylim"
    assert x.size > 200, f"only {x.size} visible in-bounds points"


def test_tab1_oven_curve_units_and_bounds(window: MainWindow) -> None:
    """Tab 1 renders all 400 points in metres on ``[0, Lfour]``."""
    p = window.parameter_tab
    ax = p.plotCanvas.ax
    assert ax.get_xlabel() == "z (m)"
    assert ax.get_xlim() == (0.0, pytest.approx(0.065))
    line = _oven_curve(ax)
    assert len(line.get_xdata()) == 400
    assert float(np.max(line.get_xdata())) == pytest.approx(0.065)
    _assert_curve_in_bounds(ax)


def test_tab1_oven_curve_tracks_lfour_and_live_tmax(
    window: MainWindow,
) -> None:
    """Curve follows ``Lfour`` edits and the live ``Tmax`` from Tab 4."""
    p, d = window.parameter_tab, window.direct_tab
    p.LfourEdit.setText("0.08")
    assert p.plotCanvas.ax.get_xlim()[1] == pytest.approx(0.08)
    _assert_curve_in_bounds(p.plotCanvas.ax)
    assert float(
        np.max(_oven_curve(p.plotCanvas.ax).get_xdata())
    ) == pytest.approx(0.08)
    d.TmaxEdit.setText("2000")
    assert "2000.0" in p.plotCanvas.ax.get_title()
    _assert_curve_in_bounds(p.plotCanvas.ax)


def test_tabs45_pre_run_curve_bounds_and_view_gating(
    window: MainWindow,
) -> None:
    """Tabs 4-5 render the pre-run furnace curve only for the view."""
    d, o = window.direct_tab, window.optimization_tab
    for tab in (d, o):
        assert tab.viewCombo.currentText() == TEMPERATURE_VIEW
        _assert_curve_in_bounds(tab.plotCanvas.ax)
        # Un-run non-temperature views keep the empty-state prompt.
        tab.viewCombo.setCurrentText("Velocity V (m/min)")
        assert not tab.plotCanvas.has_finite_data()
        tab.viewCombo.setCurrentText(TEMPERATURE_VIEW)
        _assert_curve_in_bounds(tab.plotCanvas.ax)


def test_formula_typing_not_blocked_by_validators(
    window: MainWindow,
) -> None:
    """Real keystrokes type letters/operators; constants plot flat."""
    p = window.parameter_tab
    edit = p.furnaceProfileEdit
    assert edit.validator() is None  # no QDoubleValidator on formula box
    edit.clear()
    QTest.keyClicks(edit, "exp(-(z-0.03)^2/0.001)")
    assert edit.text() == "exp(-(z-0.03)^2/0.001)"
    p.refresh_furnace_profile()
    assert len(_oven_curve(p.plotCanvas.ax).get_xdata()) == 400
    _assert_curve_in_bounds(p.plotCanvas.ax)

    edit.clear()
    QTest.keyClicks(edit, "1")
    assert edit.text() == "1"
    p.refresh_furnace_profile()
    line = _oven_curve(p.plotCanvas.ax)
    y = np.asarray(line.get_ydata(), dtype=float)
    assert y.size == 400 and np.isfinite(y).all()
    assert np.allclose(y, 1.0)  # 0-d constant broadcast, no shape error
    _assert_curve_in_bounds(p.plotCanvas.ax)

    j = window.jacket_tab
    assert j.viscosityEdit.validator() is None
    j.viscosityEdit.clear()
    QTest.keyClicks(j.viscosityEdit, "10^(-7.946)*exp(66337/T)")
    assert j.viscosityEdit.text() == "10^(-7.946)*exp(66337/T)"
    assert j.viscosityEdit.property("formula_valid") is True


def test_invalid_furnace_profile_edit_is_caught(window: MainWindow) -> None:
    """Invalid/constant edits never abort the cross-tab refresh."""
    p = window.parameter_tab
    p.furnaceProfileEdit.setText("bad((")
    assert not p.plotCanvas.has_finite_data()
    p.furnaceProfileEdit.setText("0.95")
    assert p.plotCanvas.has_finite_data()
    assert np.allclose(
        _oven_curve(p.plotCanvas.ax).get_ydata(), 0.95
    )


def test_plot_canvas_fills_panel_and_window_fits_laptop(
    qapp, make_window
) -> None:
    """Matplotlib canvas >= 70% of the panel; window fits 1280x800."""
    win = make_window()
    win.resize(1280, 800)
    win.show()
    qapp.processEvents()
    assert win.minimumSizeHint().height() <= 820
    for tab in (
        win.parameter_tab, win.direct_tab, win.optimization_tab,
    ):
        win.tabs.setCurrentWidget(tab)
        qapp.processEvents()
        pc = tab.plotCanvas
        assert pc.height() > 0
        assert pc.canvas.height() >= 0.7 * pc.height()


# ---------------------------------------------------------------------------
# A6: German-locale decimal fix, full Nnested gating, horizontal Direct
# splitter, and last-session persistence (ui_state round-trips).
# ---------------------------------------------------------------------------


def test_german_locale_forced_to_c(qapp, make_window) -> None:
    """A de_DE OS locale never leaks ',' into numeric fields."""
    german = QLocale(QLocale.Language.German, QLocale.Country.Germany)
    QLocale.setDefault(german)
    try:
        win = make_window()
        assert QLocale().language() == QLocale.Language.C
        assert QLocale().decimalPoint() == "."
        j, d, o = (
            win.jacket_tab, win.direct_tab, win.optimization_tab
        )
        assert j.d0Edit.text() == "2.4"  # '.', never ','
        assert d.TmaxEdit.text() == "1806.9"
        assert o.tfEdit.text() == "3.5"
        # Typing '.' decimals works via real keystrokes.
        j.d0Edit.clear()
        QTest.keyClicks(j.d0Edit, "2.65")
        qapp.processEvents()
        assert j.d0Edit.text() == "2.65"
        d.PcoreEdit.clear()
        QTest.keyClicks(d.PcoreEdit, "12.75")
        qapp.processEvents()
        assert d.PcoreEdit.text() == "12.75"
    finally:
        QLocale.setDefault(QLocale.system())


def test_nb_nested_gating_across_all_tabs(window: MainWindow) -> None:
    """Nnested blocks/enables Ring 2 + Ring 3 widgets on all 3 tabs."""
    c, d, o = (
        window.capillaries_tab, window.direct_tab,
        window.optimization_tab,
    )

    def assert_ring2(enabled: bool) -> None:
        # Capillaries: Ring-2 box + Dc02/dc01 badge.
        assert c.ring_boxes[1].isEnabled() is enabled
        assert c.nestedBadges[0].isEnabled() is enabled
        # Direct: Pcap2 input/label, per-ring badge, inter-ring badge.
        assert d.pcapEdits[1].isEnabled() is enabled
        assert d.pcapLabels[1].isEnabled() is enabled
        assert d.ringRatioBadges[1].isEnabled() is enabled
        assert d.maxNest2Badge.isEnabled() is enabled
        # Optimization: Pcap2 bounds + labels, badges, solved readout.
        assert o.pcapMinEdits[1].isEnabled() is enabled
        assert o.pcapMaxEdits[1].isEnabled() is enabled
        assert o.pcapMinLabels[1].isEnabled() is enabled
        assert o.pcapMaxLabels[1].isEnabled() is enabled
        assert o.nestedBadges[0].isEnabled() is enabled
        assert o.solvedPcapLabels[1].isEnabled() is enabled

    def assert_ring3(enabled: bool) -> None:
        assert c.ring_boxes[2].isEnabled() is enabled
        assert c.nestedBadges[1].isEnabled() is enabled
        assert d.pcapEdits[2].isEnabled() is enabled
        assert d.pcapLabels[2].isEnabled() is enabled
        assert d.ringRatioBadges[2].isEnabled() is enabled
        assert d.maxNest3Badge.isEnabled() is enabled
        assert o.pcapMinEdits[2].isEnabled() is enabled
        assert o.pcapMaxEdits[2].isEnabled() is enabled
        assert o.pcapMinLabels[2].isEnabled() is enabled
        assert o.pcapMaxLabels[2].isEnabled() is enabled
        assert o.nestedBadges[1].isEnabled() is enabled
        assert o.solvedPcapLabels[2].isEnabled() is enabled

    # Nnested = 1 (default): Ring 2 and Ring 3 fully blocked.
    assert_ring2(False)
    assert_ring3(False)
    # Nnested = 2: Ring 2 unlocked, Ring 3 still blocked.
    c.nestedSpinBox.setValue(2)
    assert_ring2(True)
    assert_ring3(False)
    # Nnested = 3: everything unlocked.
    c.nestedSpinBox.setValue(3)
    assert_ring2(True)
    assert_ring3(True)
    # Back to 1: blocked again.
    c.nestedSpinBox.setValue(1)
    assert_ring2(False)
    assert_ring3(False)


def test_direct_tab_horizontal_splitter(qapp, make_window) -> None:
    """Direct tab: controls left, plot/schematic right (>= 450 px tall)."""
    win = make_window()
    win.resize(1280, 800)
    win.show()
    qapp.processEvents()
    d = win.direct_tab
    win.tabs.setCurrentWidget(d)
    qapp.processEvents()
    splitter = d.splitter
    assert isinstance(splitter, QSplitter)
    assert splitter.orientation() == Qt.Orientation.Horizontal
    assert splitter.count() == 2
    # Left pane: scroll-wrapped controls hosting the process group box.
    assert isinstance(splitter.widget(0), QScrollArea)
    assert splitter.widget(0).widget().isAncestorOf(
        d.pcapEdits[0]
    )
    # Right pane: view dropdown + view stack (plot + cross-section).
    assert splitter.widget(1).isAncestorOf(d.view_stack)
    assert splitter.widget(1).isAncestorOf(d.plotCanvas)
    assert splitter.sizes()[1] > splitter.sizes()[0]
    assert d.plotCanvas.canvas.height() >= 450


def test_main_defaults_to_last_session_config(tmp_path, monkeypatch) -> None:
    """``uv run harf-drawing`` reuses the user's default config path."""
    import app.main as m

    session = tmp_path / "session.json"
    monkeypatch.setattr(
        m, "default_user_config_path", lambda: session
    )
    assert m._resolve_config_path(m._parse_args([])) == session
    explicit = tmp_path / "explicit.json"
    args = m._parse_args(["--config", str(explicit)])
    assert m._resolve_config_path(args) == explicit


def test_close_reopen_session_persistence_full_restore(
    qapp, tmp_path, make_window
) -> None:
    """Closing + reopening restores all 5 tabs incl. inactive rings."""
    path = tmp_path / "fresh" / "deep" / "session.json"
    win = make_window(config_path=path)
    # Parameters / Jacket / Capillaries (incl. inactive Ring 2 edits).
    win.parameter_tab.drawTensionEdit.setText("90")
    win.jacket_tab.d0Edit.setText("2.6")
    win.capillaries_tab.dcEdits[1].setText("0.36")
    win.capillaries_tab.dccEdits[1].setText("0.30")
    # Direct: process values incl. the inactive Ring-2 Pcap.
    win.direct_tab.TmaxEdit.setText("1799.5")
    win.direct_tab.pcapEdits[1].setText("77.7")
    # Optimization: every target and bound, incl. inactive rings.
    o = win.optimization_tab
    o.tfEdit.setText("3.8")
    o.Dcf1Edit.setText("115")
    o.DcoreEdit.setText("160")
    o.tmaxMinEdit.setText("1700")
    o.tmaxMaxEdit.setText("1900")
    o.pcoreMinEdit.setText("11")
    o.pcoreMaxEdit.setText("21")
    o.pcapMinEdits[0].setText("55")
    o.pcapMaxEdits[0].setText("160")
    o.pcapMinEdits[1].setText("60")
    o.pcapMaxEdits[1].setText("170")
    cleanup_widget(qapp, win)
    assert path.exists()  # parent dirs auto-created on first save
    payload = json.loads(path.read_text())
    assert payload["ui_state"]["direct_pcap"][1] == "77.7"
    assert payload["ui_state"]["optim_pcap_min"][1] == "60"

    win2 = make_window(config_path=path)
    assert win2.parameter_tab.drawTensionEdit.text() == "90"
    assert win2.jacket_tab.d0Edit.text() == "2.6"
    assert win2.direct_tab.TmaxEdit.text() == "1799.5"
    assert win2.direct_tab.pcapEdits[1].text() == "77.7"
    assert win2.capillaries_tab.dcEdits[1].text() == "0.36"
    assert win2.capillaries_tab.dccEdits[1].text() == "0.30"
    o2 = win2.optimization_tab
    assert o2.tfEdit.text() == "3.8"
    assert o2.Dcf1Edit.text() == "115"
    assert o2.DcoreEdit.text() == "160"
    assert o2.tmaxMinEdit.text() == "1700"
    assert o2.tmaxMaxEdit.text() == "1900"
    assert o2.pcoreMinEdit.text() == "11"
    assert o2.pcoreMaxEdit.text() == "21"
    assert o2.pcapMinEdits[0].text() == "55"
    assert o2.pcapMaxEdits[0].text() == "160"
    assert o2.pcapMinEdits[1].text() == "60"
    assert o2.pcapMaxEdits[1].text() == "170"
    # Switching Nnested keeps every typed ring value and unlocks it.
    win2.capillaries_tab.nestedSpinBox.setValue(2)
    assert win2.capillaries_tab.dcEdits[1].text() == "0.36"
    assert win2.capillaries_tab.dcEdits[1].isEnabled()
    assert o2.pcapMinEdits[1].isEnabled()
    cleanup_widget(qapp, win2)


def test_save_load_config_restores_ui_state(
    window: MainWindow, tmp_path
) -> None:
    """Save/Load Config round-trips inactive Ring 2/3 fields too."""
    path = tmp_path / "manual.json"
    window.capillaries_tab.dcEdits[2].setText("0.25")
    window.optimization_tab.pcapMaxEdits[2].setText("310")
    window.save_config(path)
    window.capillaries_tab.dcEdits[2].setText("0.99")
    window.optimization_tab.pcapMaxEdits[2].setText("999")
    window.load_config(path)
    assert window.capillaries_tab.dcEdits[2].text() == "0.25"
    assert window.optimization_tab.pcapMaxEdits[2].text() == "310"


# ---------------------------------------------------------------------------
# A7: Vf m/min units, closed-form contact badge, nested schematic,
#     compact final-outputs table, resolved fonts & fast tab switches.
# ---------------------------------------------------------------------------


def test_m_per_s_to_m_per_min_conversion() -> None:
    """1 m/s == 60 m/min; arrays pass through elementwise."""
    assert m_per_s_to_m_per_min(1.0 / 60.0) == pytest.approx(1.0)
    arr = np.array([1.0 / 60.0, 2.0 / 60.0])
    out = m_per_s_to_m_per_min(arr)
    assert isinstance(out, np.ndarray)
    assert out.shape == arr.shape
    assert out[1] == pytest.approx(2.0)


def test_feed_speed_w0_stays_mm_per_min(window: MainWindow) -> None:
    """w0 keeps the mm/min convention: 4 mm/min == 4/60000 m/s."""
    assert window.build_inputs().w0 == pytest.approx(4.0 / 60000.0)


def test_optimization_contact_badge_closed_form(
    window: MainWindow,
) -> None:
    """Default preview: Rcf1/Rcontact,f = 55/94; red from Ncap = 8."""
    o = window.optimization_tab
    o.update_preview()
    assert o.contactBadge.ratio == pytest.approx(55.0 / 94.0, rel=1e-6)
    assert o.contactBadge.is_ok is True
    window.capillaries_tab.ncapSpinBox.setValue(8)
    assert o.contactBadge.ratio is not None
    assert o.contactBadge.ratio >= 1.0
    assert o.contactBadge.is_ok is False
    window.capillaries_tab.ncapSpinBox.setValue(2)
    assert o.contactBadge.is_ok is True


def test_compute_capillary_centers_nested_rings() -> None:
    """3 nested rings x 6 azimuths -> [6, 6, 6] centers at 60/76/85."""
    rings = compute_capillary_centers(
        100.0, [40.0, 20.0, 8.0], [36.0, 17.0, 6.0], 6
    )
    assert [len(ring) for ring in rings] == [6, 6, 6]
    for ring, dist in zip(rings, [60.0, 76.0, 85.0], strict=True):
        for x, y in ring:
            assert float(np.hypot(x, y)) == pytest.approx(dist)
    # Exactly one capillary per azimuth per ring: theta_k = 2*pi*k/6.
    for ring in rings:
        angles = sorted(
            float(np.arctan2(y, x)) % (2.0 * np.pi) for x, y in ring
        )
        assert angles == pytest.approx(
            [2.0 * np.pi * k / 6.0 for k in range(6)]
        )


def test_solved_max_contact_badge(
    window: MainWindow, success_result: SimulationResult
) -> None:
    """set_solution fills solvedMaxContactBadge = max Rc1/Rcontact."""
    o = window.optimization_tab
    expected = float(np.max(success_result.Rc[0] / success_result.R_contact))
    assert success_result.max_rc1_over_rcontact == pytest.approx(expected)
    solution = OptimizationResult(
        status=SimulationStatus.SUCCESS,
        targets=None,
        Tmax_C=1806.9,
        Pcore=1560.0,
        Pcap=(6340.0,),
        result=success_result,
        cost=0.0,
    )
    o.set_solution(solution)
    assert o.solvedMaxContactBadge.ratio == pytest.approx(expected, rel=1e-6)
    if expected < 1.0:
        assert o.solvedMaxContactBadge.is_ok is True
    else:
        assert o.solvedMaxContactBadge.is_ok is False
    # Red styling contract: a ratio >= 1 flips the badge red.
    o.solvedMaxContactBadge.set_ratio(1.5, 1.0)
    assert o.solvedMaxContactBadge.is_ok is False
    # A failed optimization resets the badge to the placeholder state.
    bad = run_optimization(
        default_simulation_inputs(),
        OptimizationInputs(
            tf=um_to_m(200.0),  # impossible: tf >> Dcf1
            Dcf1=um_to_m(110.0),
            Dcore=um_to_m(156.0),
        ),
    )
    assert bad.status == SimulationStatus.INFEASIBLE
    o.set_solution(bad)
    assert o.solvedMaxContactBadge.ratio is None


def test_velocity_view_and_legend_in_m_per_min(
    window: MainWindow, success_result: SimulationResult
) -> None:
    """Velocity view + end-value legend report w*60 m/min."""
    d = window.direct_tab
    d.set_result(success_result)
    d.viewCombo.setCurrentText("Velocity V (m/min)")
    line = d.plotCanvas.ax.get_lines()[0]
    y = np.asarray(line.get_ydata(), dtype=float)
    assert y[-1] == pytest.approx(success_result.w[-1] * 60.0, rel=1e-6)
    assert d.plotCanvas.ax.get_ylabel() == "w (m/min)"
    legend_texts = [
        t.get_text() for t in d.plotCanvas.ax.get_legend().get_texts()
    ]
    vf_texts = [t for t in legend_texts if t.startswith("Vf =")]
    assert vf_texts, "no Vf end-value legend entry"
    assert "m/min" in vf_texts[0]
    assert float(vf_texts[0].split("=")[1].split()[0]) == pytest.approx(
        success_result.w[-1] * 60.0, abs=0.01
    )


def test_final_output_box_compact_and_always_visible(
    qapp, make_window
) -> None:
    """Final-outputs table fits the left pane at 1280x800, pre-run too."""
    win = make_window()
    win.resize(1280, 800)
    win.show()
    qapp.processEvents()
    d = win.direct_tab
    win.tabs.setCurrentWidget(d)
    qapp.processEvents()
    # Visible pre-run with placeholder values (no run yet).
    assert d.finalOutputBox.isVisibleTo(d)
    assert d.kpiVf.value_text() == "--"
    assert d.finalContactBadge.ratio is None
    # Compact: fits the left scroll pane with zero horizontal overflow.
    scroll = d.splitter.widget(0)
    assert isinstance(scroll, QScrollArea)
    assert d.finalOutputBox.sizeHint().width() <= scroll.viewport().width()
    assert scroll.horizontalScrollBar().maximum() == 0


def test_tab_switch_latency_below_16ms(
    qapp, success_result: SimulationResult, make_window
) -> None:
    """Average tab-switch cost stays under 16 ms with results loaded."""
    win = make_window()
    win.resize(1280, 800)
    win.show()
    qapp.processEvents()
    d, o = win.direct_tab, win.optimization_tab
    d.set_result(success_result)
    d.viewCombo.setCurrentText(SCHEMATIC_VIEW)
    o.set_solution(OptimizationResult(
        status=SimulationStatus.SUCCESS,
        targets=None,
        Tmax_C=1806.9,
        Pcore=1560.0,
        Pcap=(6340.0,),
        result=success_result,
        cost=0.0,
    ))
    qapp.processEvents()
    # Warm up every tab once (deferred rasters, layout passes).
    for i in range(win.tabs.count()):
        win.tabs.setCurrentIndex(i)
        qapp.processEvents()
    times: list[float] = []
    for _ in range(3):
        for i in range(win.tabs.count()):
            t0 = time.perf_counter()
            win.tabs.setCurrentIndex(i)
            times.append(time.perf_counter() - t0)
            qapp.processEvents()
    avg = sum(times) / len(times)
    assert avg < 0.016, f"avg tab switch {avg * 1e3:.1f} ms"


def test_qss_font_declarations_resolved(qapp) -> None:
    """QSS font-family lists only resolved families (no bare monospace)."""
    from PySide6.QtGui import QFontDatabase

    installed = set(QFontDatabase.families())
    qss = build_cyberpunk_qss()
    declarations = re.findall(r"font-family:\s*([^;]+);", qss)
    assert declarations
    for decl in declarations:
        names = re.findall(r"'([^']+)'", decl)
        assert names, f"unresolved font-family: {decl!r}"
        for name in names:
            assert name in installed or name == "DejaVu Sans Mono"
            assert name.lower() not in ("monospace", "sans-serif", "serif")
    # The resolved mono family is a real installed family, never a generic.
    mono = mono_font_family()
    assert mono in installed or mono == "DejaVu Sans Mono"


def test_matplotlib_monospace_stack_resolves_silently() -> None:
    """The Matplotlib mono stack resolves with zero findfont warnings."""
    import logging

    import matplotlib as mpl
    from matplotlib.font_manager import FontProperties, findfont

    from app.theme import configure_matplotlib_fonts

    configure_matplotlib_fonts()
    families = list(mpl.rcParams["font.monospace"])
    assert families[-1] == "DejaVu Sans Mono"
    messages: list[str] = []

    class _Capture(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            messages.append(record.getMessage())

    handler = _Capture()
    logger = logging.getLogger("matplotlib.font_manager")
    logger.addHandler(handler)
    try:
        resolved = findfont(FontProperties(family=families))
    finally:
        logger.removeHandler(handler)
    assert not messages, f"findfont warnings: {messages}"
    assert FontProperties(fname=resolved).get_name() in families


# ---------------------------------------------------------------------------
# A10 / A12: no-wheel filter, asset paths, update dialog & zero-network
# ---------------------------------------------------------------------------


def test_no_wheel_filter_blocks_and_forwards(qapp) -> None:
    """Wheel over spinboxes / combos / sliders never changes values.

    The intercepted events are re-posted to the enclosing
    ``QScrollArea`` viewport, so page scrolling keeps working while
    the pointer is over an input widget.
    """
    filt = install_no_wheel_filter(qapp)
    assert filt is not None

    spin = QSpinBox()
    spin.setRange(0, 100)
    spin.setValue(5)
    dspin = QDoubleSpinBox()
    dspin.setRange(0.0, 100.0)
    dspin.setValue(5.0)
    combo = QComboBox()
    combo.addItems(("a", "b", "c"))
    slider = QSlider(Qt.Orientation.Horizontal)
    slider.setRange(0, 100)
    slider.setValue(5)

    # Tall host inside a small scroll area so scrolling is possible.
    host = QWidget()
    host.setMinimumHeight(600)
    host_layout = QVBoxLayout(host)
    for widget in (spin, dspin, combo, slider):
        host_layout.addWidget(widget)
    area = QScrollArea()
    area.setWidget(host)
    area.resize(200, 150)
    area.show()
    try:
        qapp.processEvents()
        bar = area.verticalScrollBar()
        bar.setValue(0)
        assert bar.maximum() > 0

        for widget in (spin, dspin, combo, slider):
            QApplication.sendEvent(widget, wheel_event(widget))  # unfocused
            qapp.processEvents()
            widget.setFocus()  # focused: the guard is focus-independent
            qapp.processEvents()
            QApplication.sendEvent(widget, wheel_event(widget))
            qapp.processEvents()
        assert spin.value() == 5
        assert dspin.value() == 5.0
        assert combo.currentIndex() == 0
        assert slider.value() == 5
        # The swallowed events were forwarded to the enclosing scroll area.
        assert bar.value() > 0
    finally:
        cleanup_widget(qapp, area)


def test_asset_paths_absolute_from_any_cwd(
    qapp, tmp_path, monkeypatch, make_window
) -> None:
    """Logo/GitHub icons resolve absolutely and exist from any cwd."""
    from app import main_window

    for p in (main_window._LOGO_PATH, main_window._GITHUB_ICON_PATH):
        assert p.is_absolute()
        assert p.exists()
    monkeypatch.chdir(tmp_path)
    assert main_window._LOGO_PATH.exists()
    assert main_window._GITHUB_ICON_PATH.exists()
    # The full window (icons included) builds fine from tmp_path.
    win = make_window(config_path=tmp_path / "cfg.json")
    assert not win.windowIcon().isNull()


def test_main_window_startup_makes_zero_network_calls(
    qapp, monkeypatch, make_window
) -> None:
    """Constructing the main window never touches the network."""
    calls: list = []

    def _record(*args, **kwargs):
        calls.append(args)

    monkeypatch.setattr(urllib.request, "urlopen", _record)
    win = make_window()
    assert win.windowTitle() == "HARF Drawing Simulation Workstation"
    # The status-bar permanent widget carries the version.
    assert win.version_label.text() == f"v{updater.get_app_version()}"
    assert calls == []


def test_update_action_on_toolbar_and_help_menu(qapp, make_window) -> None:
    """"Check for Updates..." lives on the Main toolbar and Help menu."""
    win = make_window()
    toolbars = [
        tb for tb in win.findChildren(QToolBar)
        if tb.windowTitle() == "Main"
    ]
    assert len(toolbars) == 1
    toolbar_texts = [a.text() for a in toolbars[0].actions()]
    assert "Check for Updates..." in toolbar_texts
    help_menu = next(
        m
        for m in win.findChildren(QMenu)
        if m.title().replace("&", "") == "Help"
    )
    menu_texts = [a.text() for a in help_menu.actions()]
    assert "Check for &Updates..." in menu_texts
    assert isinstance(win.update_action, QAction)


def test_update_dialog_open_close_with_mocked_fetch(
    qapp, monkeypatch, make_window
) -> None:
    """Opening the dialog runs the (mocked) check, populates the UI and
    joins the worker thread on close (zero live network calls)."""
    import app.workers as workers_mod

    def fake_fetch(
        repo="nhj717/HARF-drawing", current_version=None, timeout=15.0
    ):
        return updater.UpdateCheckResult(
            status=updater.UpdateStatus.UPDATE_AVAILABLE,
            current_version="0.1.0",
            latest_version="v0.2.0",
            release=updater.ReleaseInfo(
                tag="v0.2.0",
                name="v0.2.0",
                html_url=(
                    "https://github.com/nhj717/HARF-drawing/releases/"
                    "tag/v0.2.0"
                ),
                prerelease=False,
                published_at=None,
                assets=(
                    updater.ReleaseAsset("SHA256SUMS.txt", "https://u/s"),
                ),
                body="## Release notes\n- faster drawing",
            ),
        )

    monkeypatch.setattr(workers_mod, "fetch_latest_release", fake_fetch)
    win = make_window()
    try:
        win.update_action.trigger()
        dlg = win._update_dialog
        assert isinstance(dlg, UpdateDialog)
        # Pump until the queued check result lands in the UI.
        deadline = time.monotonic() + 5.0
        while (
            dlg._check_worker is None or dlg._check_worker.isRunning()
        ) and time.monotonic() < deadline:
            qapp.processEvents()
        deadline = time.monotonic() + 5.0
        while (
            "v0.2.0" not in dlg.status_label.text()
            and time.monotonic() < deadline
        ):
            qapp.processEvents()
        assert "v0.2.0" in dlg.status_label.text()
        # Release notes body from the GitHub payload is displayed.
        assert (
            dlg.notes_edit.toPlainText() == "## Release notes\n- faster "
            "drawing"
        )
        # SOURCE_GIT has no downloadable asset: refusal, no action button.
        assert not dlg.action_button.isVisibleTo(dlg)
        worker = dlg._check_worker
        assert worker is not None
        dlg.close()
        qapp.processEvents()
        assert not worker.isRunning()
        assert win._update_dialog is None
    finally:
        if win._update_dialog is not None:
            win._update_dialog.close()


def test_dialogs_package_exports_update_dialog() -> None:
    from app.dialogs import UpdateDialog as ReExported
    from app.dialogs.update_dialog import UpdateDialog as Direct

    assert ReExported is Direct


def test_double_edit_validator_accepts_decimals_and_scientific_rejects_letters(
    qapp, window: MainWindow
) -> None:
    """make_double_edit pins a C-locale scientific double validator."""
    sigma_edit = window.parameter_tab.sigmaEdit
    validator = sigma_edit.validator()
    assert isinstance(validator, QDoubleValidator)
    assert validator.notation() == QDoubleValidator.Notation.ScientificNotation
    assert validator.locale().decimalPoint() == "."

    sigma_edit.clear()
    QTest.keyClicks(sigma_edit, "5.67e-08")
    QTest.keyClicks(sigma_edit, "abc,")
    assert sigma_edit.text() == "5.67e-08"

    probe = make_double_edit(0.0, 0.0, 1e3)
    try:
        probe.clear()
        QTest.keyClicks(probe, "3.5xyz,")
        assert probe.text() == "3.5"
    finally:
        cleanup_widget(qapp, probe)

    assert window.jacket_tab.viscosityEdit.validator() is None
    assert window.capillaries_tab.viscEdits[0].validator() is None


def test_material_comparison_plots_partial_nan_formula(
    qapp, window: MainWindow
) -> None:
    """Partially NaN formula arrays mask non-finite points cleanly."""
    j = window.jacket_tab
    j.propertyCombo.setCurrentText("Viscosity")
    j.viscosityEdit.setText("1.45 + 0 * sqrt(T - 1900)")
    j.refresh_material_comparison(window.capillaries_tab.material_exprs())
    qapp.processEvents()
    lines = j.plotCanvas.ax.get_lines()
    assert len(lines) == 2
    ydata = np.asarray(lines[0].get_ydata(), dtype=float)
    assert np.isnan(ydata).any()
    assert np.isfinite(ydata).any()
    np.testing.assert_allclose(ydata[np.isfinite(ydata)], 1.45, rtol=1e-12)
