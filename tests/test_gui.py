"""Headless offscreen Qt GUI tests for the 6-tab workstation (A1-A4, A8).

Run with ``QT_QPA_PLATFORM=offscreen uv run pytest tests/test_gui.py``.
"""

from __future__ import annotations

import json
import math
import os
import re
import time
import urllib.request
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from matplotlib.colors import to_hex
from matplotlib.patches import Circle, Wedge
from scipy.special import erf

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QLocale, QPoint, QPointF, Qt
from PySide6.QtGui import QAction, QImage, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QMenu,
    QScrollArea,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from app import updater
from app.dialogs.sem_inspector import SemApplyPayload, SemInspectorDialog
from app.dialogs.update_dialog import UpdateDialog
from app.main import main
from app.main_window import MainWindow
from app.tabs.tab_scaling import (
    MODE_BACKCALC,
    MODE_FORWARD,
    SUBMODE_FIXED_JACKET,
    ScalingTab,
)
from app.theme import (
    build_cyberpunk_qss,
    mono_font_family,
)
from app.widgets.cross_section_canvas import (
    compute_capillary_centers,
)
from app.widgets.no_wheel import install_no_wheel_filter
from app.widgets.plot_canvas import (
    SCHEMATIC_VIEW,
    TEMPERATURE_VIEW,
    TENSION_VIEW,
)
from app.widgets.validators import read_double
from app.workers import OptimizationWorker, SimulationWorker
from src.io_utils import read_results_table
from src.models import (
    DEFAULT_RHO,
    OptimizationInputs,
    OptimizationResult,
    SimulationResult,
    SimulationStatus,
    TargetError,
    compute_derived_targets,
    default_optimization_inputs,
    default_simulation_inputs,
    m_per_s_to_m_per_min,
    mbar_to_pa,
    um_to_m,
)
from src.scaling import (
    ScalingError,
    compute_forward_scaling,
    get_scaling_presets,
)
from src.sem_metrology import ScaleCalibration, load_microscope_rgb
from src.solvers import run_direct_simulation, run_optimization


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance() or QApplication(["test-harf"])
    yield app


@pytest.fixture()
def window(qapp) -> MainWindow:
    win = MainWindow()
    yield win
    win.close()


def _wait_for_result(qapp, tab, timeout_s: float = 60.0) -> SimulationResult:
    """Pump the event loop until the worker delivers a result."""
    deadline = time.monotonic() + timeout_s
    while tab.result is None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert tab.result is not None, "worker never produced a result"
    return tab.result


# ---------------------------------------------------------------------------
# A1: tabs, defaults, dynamic rings, badges, formulas
# ---------------------------------------------------------------------------


def test_all_tabs_instantiated(window: MainWindow) -> None:
    labels = [
        window.tabs.tabText(i) for i in range(window.tabs.count())
    ]
    assert labels == [
        "Parameters", "Jacket", "Capillaries", "Direct computation",
        "Optimization", "Cane & Stack",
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
    result = _wait_for_result(qapp, window.direct_tab)
    assert result.status == SimulationStatus.INPUT_ERROR
    assert window.direct_tab.banner_visible()
    assert "Invalid" in window.direct_tab.diag_banner.text()
    assert result.finite()


# ---------------------------------------------------------------------------
# A2: 12 plot views, cursor readout, zmSlider, partial trajectories
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def success_result() -> SimulationResult:
    return run_direct_simulation(default_simulation_inputs())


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
    result = _wait_for_result(qapp, window.direct_tab)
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

    monkeypatch.setattr(td.QFileDialog, "getSaveFileName", staticmethod(fake_save))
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


def test_close_event_autosaves_config(qapp, tmp_path) -> None:
    path = tmp_path / "autosave.json"
    win = MainWindow(config_path=path)
    win.direct_tab.TmaxEdit.setText("1800.4")
    win.close()
    payload = json.loads(path.read_text())
    assert payload["simulation"]["Tmax_C"] == pytest.approx(1800.4)
    # Loading that config restores the values.
    win2 = MainWindow(config_path=path)
    assert win2.direct_tab.TmaxEdit.text() == "1800.4"
    win2.close()


def test_main_help_exits_cleanly(capsys) -> None:
    with pytest.raises(SystemExit) as exc:
        main(["--help"])
    assert exc.value.code == 0
    assert "harf-drawing" in capsys.readouterr().out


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


def test_plot_canvas_fills_panel_and_window_fits_laptop(qapp) -> None:
    """Matplotlib canvas >= 70% of the panel; window fits 1280x800."""
    win = MainWindow()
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
    win.close()


# ---------------------------------------------------------------------------
# A6: German-locale decimal fix, full Nnested gating, horizontal Direct
# splitter, and last-session persistence (ui_state round-trips).
# ---------------------------------------------------------------------------


def test_german_locale_forced_to_c(qapp) -> None:
    """A de_DE OS locale never leaks ',' into numeric fields."""
    german = QLocale(QLocale.Language.German, QLocale.Country.Germany)
    QLocale.setDefault(german)
    try:
        win = MainWindow()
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
        win.close()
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


def test_direct_tab_horizontal_splitter(qapp) -> None:
    """Direct tab: controls left, plot/schematic right (>= 450 px tall)."""
    win = MainWindow()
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
    win.close()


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
    qapp, tmp_path
) -> None:
    """Closing + reopening restores all 5 tabs incl. inactive rings."""
    path = tmp_path / "fresh" / "deep" / "session.json"
    win = MainWindow(config_path=path)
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
    win.close()
    assert path.exists()  # parent dirs auto-created on first save
    payload = json.loads(path.read_text())
    assert payload["ui_state"]["direct_pcap"][1] == "77.7"
    assert payload["ui_state"]["optim_pcap_min"][1] == "60"

    win2 = MainWindow(config_path=path)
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
    win2.close()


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


def test_final_output_box_compact_and_always_visible(qapp) -> None:
    """Final-outputs table fits the left pane at 1280x800, pre-run too."""
    win = MainWindow()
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
    win.close()


def test_tab_switch_latency_below_16ms(
    qapp, success_result: SimulationResult
) -> None:
    """Average tab-switch cost stays under 16 ms with results loaded."""
    win = MainWindow()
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
    win.close()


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


def test_scaling_tab_back_calc_recovers_preset(qapp) -> None:
    """Back-calc with a fixed jacket recovers the preset-0 cane."""
    win = MainWindow()
    s = win.scaling_tab
    s.modeCombo.setCurrentText(MODE_BACKCALC)
    s.subModeCombo.setCurrentText(SUBMODE_FIXED_JACKET)
    assert read_double(s.odcEdit) == pytest.approx(3.8, rel=1e-6)
    assert read_double(s.dcorecEdit) == pytest.approx(1.4, rel=1e-6)
    assert read_double(s.dcEdits[0]) == pytest.approx(0.45, rel=1e-6)
    assert read_double(s.tcEdits[0]) == pytest.approx(0.05, rel=1e-6)
    assert read_double(s.sjEdit) == pytest.approx(40.0, rel=1e-6)
    # Back-calc writes S_j with exactly 2 decimals.
    assert re.fullmatch(r"\d+\.\d{2}", s.sjEdit.text())
    assert s._result is not None
    assert s._result.feasibility.all_ok
    win.close()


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


def test_scaling_ui_state_round_trip(qapp, tmp_path) -> None:
    """Scaling-tab edits survive a config save / reload cycle."""
    cfg = tmp_path / "cfg.json"
    win = MainWindow(config_path=cfg)
    win.scaling_tab.sieEdit.setText("1.75")
    win.close()
    win2 = MainWindow(config_path=cfg)
    assert win2.scaling_tab.sieEdit.text() == "1.75"
    win2.close()


def test_scaling_persistence_round_trip_forward(qapp, tmp_path) -> None:
    """Forward-mode Cane & Stack state (edits, sliders, Stage-1
    stack) survives a close / reopen round trip without clobber."""
    cfg = tmp_path / "fwd.json"
    win = MainWindow(config_path=cfg)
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
    for legacy in ("preset", "unit", "stack_spec", "stack_param"):
        assert legacy not in before
    win.close()

    win2 = MainWindow(config_path=cfg)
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
    win2.close()


def test_scaling_stack_render_all_nested_capillaries(qapp) -> None:
    """Stage-1 stack readout lists d_st/t_st for every enabled nested
    capillary (1..nb) and omits disabled indices (nb+1..3)."""
    win = MainWindow()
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
    win.close()


def test_scaling_persistence_round_trip_backcalc(qapp, tmp_path) -> None:
    """Back-calc (nested=2) state round-trips through a config."""
    cfg = tmp_path / "back.json"
    win = MainWindow(config_path=cfg)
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
    win.close()

    win2 = MainWindow(config_path=cfg)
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
    win2.close()


def test_scaling_persistence_about_to_quit(qapp, tmp_path) -> None:
    """Cmd+Q / QApplication.quit() style exits persist Cane & Stack."""
    cfg = tmp_path / "quit.json"
    win = MainWindow(config_path=cfg)
    win.scaling_tab.sieEdit.setText("1.9")
    # Direct slot call (what quit() invokes through aboutToQuit),
    # without win.close().
    win._on_about_to_quit()
    payload = json.loads(cfg.read_text())
    assert payload["ui_state"]["scaling"]["sie"] == "1.9"

    # The real aboutToQuit signal reaches the same save path.
    win2 = MainWindow(config_path=cfg)
    win2.scaling_tab.sieEdit.setText("2.1")
    qapp.aboutToQuit.emit()
    payload = json.loads(cfg.read_text())
    assert payload["ui_state"]["scaling"]["sie"] == "2.1"
    # Slots cleaned up: a second emission is a no-op for this window.
    qapp.aboutToQuit.emit()

    win3 = MainWindow(config_path=cfg)
    assert win3.scaling_tab.sieEdit.text() == "2.1"
    win3.close()


def test_scaling_autosave_debounce(qapp, tmp_path) -> None:
    """Scaling edits arm the debounced autosave; config loads do not."""
    cfg = tmp_path / "debounce.json"
    win = MainWindow(config_path=cfg)
    assert not win._autosave_timer.isActive()
    win.scaling_tab.sieEdit.setText("1.55")
    assert win._autosave_timer.isActive()
    # Firing the debounce persists the edit to config_path.
    win._autosave_timer.timeout.emit()
    payload = json.loads(cfg.read_text())
    assert payload["ui_state"]["scaling"]["sie"] == "1.55"
    win.close()

    # Loading a config never re-arms the debounce timer...
    win2 = MainWindow(config_path=cfg)
    assert not win2._autosave_timer.isActive()
    # ...but a fresh user edit does.
    win2.scaling_tab.sjEdit.setText("44.0")
    assert win2._autosave_timer.isActive()
    win2.close()


def test_scaling_legacy_config_migration(qapp, tmp_path) -> None:
    """Legacy global-unit / preset / stack-spec keys load cleanly.

    * A legacy ``"unit": "µm"`` state (cane / jacket in µm) migrates
      into the fixed mm cane / jacket edits.
    * A legacy ``"unit": "mm"`` state (fiber in mm) migrates into the
      fixed µm fiber edits.
    * ``"preset"`` is ignored; ``"stack_param"`` is honoured only when
      the legacy spec was ``"S_stack"`` (or unset).
    """
    cfg = tmp_path / "legacy.json"
    win = MainWindow(config_path=cfg)
    s = win.scaling_tab
    df_default = read_double(s.dfEdit)
    assert df_default == pytest.approx(260.0, abs=1.0)  # µm defaults
    s.sieEdit.setText("1.71")
    win.close()
    payload = json.loads(cfg.read_text())
    scaling = payload["ui_state"]["scaling"]
    del scaling["stack_computed"]
    del scaling["s_stack"]
    scaling["preset"] = 2
    scaling["stack_spec"] = "ID_stack"
    scaling["stack_param"] = "3.1"

    # Legacy µm state: cane / jacket edits scale by 1e-3 into mm.
    scaling["unit"] = "µm"
    cfg.write_text(json.dumps(payload))
    win2 = MainWindow(config_path=cfg)
    t = win2.scaling_tab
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
    win2.close()

    # Legacy mm state: fiber edits scale by 1e3 into µm; an S_stack
    # spec lets the legacy stack_param through verbatim.
    scaling["unit"] = "mm"
    scaling["df"] = "0.3"
    scaling["stack_spec"] = "S_stack"
    cfg.write_text(json.dumps(payload))
    win3 = MainWindow(config_path=cfg)
    t3 = win3.scaling_tab
    assert read_double(t3.dfEdit) == pytest.approx(300.0, rel=1e-6)
    assert read_double(t3.odcEdit) == pytest.approx(3.8, rel=1e-6)
    assert read_double(t3.stackParamEdit) == pytest.approx(3.1, rel=1e-9)
    win3.close()


# ---------------------------------------------------------------------------
# A9: un-elided tab bar & SEM / microscope cross-section import
# ---------------------------------------------------------------------------


def test_tab_bar_never_elides(qapp, window) -> None:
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


def test_scaling_tab_sem_import_buttons(qapp, monkeypatch) -> None:
    """The cane image import button opens a cane-image file dialog.

    The fiber SEM import button was removed with the unit/preset
    simplification: only the cane button remains.
    """
    win = MainWindow()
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
    win.close()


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


def test_sem_inspector_export_summary_and_apply_all(qapp) -> None:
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
    # D_core_c = ID_c - 2 * (d_1 + 2 * t_1) from the circular estimate.
    est = dlg._estimate
    id_c = est.zeta_px * 2e-6
    d1 = est.ring_bore_px[0] * 2e-6
    t1 = est.ring_wall_px[0] * 2e-6
    assert p.d_core == pytest.approx(id_c - 2.0 * (d1 + 2.0 * t1), rel=0.02)
    assert p.d_core == pytest.approx(220.0 * 2e-6, rel=0.05)
    assert p.n_cap == 6  # inherited from the Cane & Stack tab
    assert p.nested == 2
    assert len(p.ring_bore) == 2 and len(p.ring_wall) == 2

    # The single Apply button accepts the dialog.
    dlg.applyButton.click()
    assert dlg.result() == QDialog.DialogCode.Accepted

    # The full payload lands cleanly in the Cane & Stack tab.
    win = MainWindow()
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
    win.close()
    dlg.close()


def test_sem_inspector_removed_clutter(qapp) -> None:
    """The streamlined dialog drops the caliper / bar / checkbox UI."""
    dlg = SemInspectorDialog(image=None, stage="cane", nested=2)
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
    dlg2 = SemInspectorDialog(image=None, stage="cane", known_od_mm=4.2)
    assert dlg2.knownOdEdit.text() == "4.2"
    dlg2.close()
    dlg.close()


def test_scaling_tab_apply_sem_payload_selective(qapp) -> None:
    """A wall-only payload touches only the matching thickness edits."""
    win = MainWindow()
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
    win.close()


def _mpl_event(x, y, button=1, dblclick=False):
    """Minimal matplotlib button event for inspector-canvas simulation."""
    return SimpleNamespace(xdata=x, ydata=y, button=button, dblclick=dblclick)


def test_scaling_tab_import_cane_image_loads_rgb(
    qapp, monkeypatch, tmp_path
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
    win = MainWindow()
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
    win.close()


def test_sem_inspector_known_od_calibration(qapp) -> None:
    """Known-OD_c calibration derives the pixel size from the OD circle."""
    dlg = SemInspectorDialog(image=_sem_two_ring_image(), stage="cane")
    assert not dlg._pixel_size_m
    dlg.knownOdEdit.setText("3.8")
    dlg.knownOdApplyButton.click()
    # Synthetic cane: OD radius 365 px -> diameter 730 px.
    assert dlg._pixel_size_m == pytest.approx(3.8e-3 / 730.0, rel=0.02)
    dlg.close()


def test_sem_inspector_circle_targets_and_drag(qapp) -> None:
    """3-point circles and rim drags update OD_c / ID_c."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img, calibration=ScaleCalibration(2e-6), stage="cane",
    )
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

    # ID_c: a rim drag grows the zeta circle, moving D_core_c
    # (= ID_c - 2 * (d_1 + 2 * t_1)) by twice the radial change, and
    # refreshes exportSummaryLabel live on release.
    p_before = dlg.payload()
    summary_before = dlg.exportSummaryLabel.text()
    assert p_before.d_core is not None
    ze = next(c for c in dlg._effective_circles() if c.kind == "zeta")
    dlg.toolDrag.click()
    dlg._on_press(_mpl_event(ze.xc + ze.r, ze.yc))
    dlg._on_motion(_mpl_event(ze.xc + ze.r + 40.0, ze.yc))
    dlg._on_release(_mpl_event(0.0, 0.0))
    p_drag = dlg.payload()
    assert p_drag.d_core == pytest.approx(
        p_before.d_core + 80.0 * pxm, rel=1e-3
    )
    assert dlg.exportSummaryLabel.text() != summary_before
    dlg.close()


def test_sem_inspector_polygon_draw_drag_delete(qapp) -> None:
    """Multipoint cap1/cap2 polygons drive the payload; vertex drag and
    delete live-update it, and single-tube tracing preserves n_cap."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img, calibration=ScaleCalibration(2e-6), stage="cane",
        nested=2,
    )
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

    # One representative ring-1 tube (rho = 215 px, bore / wall 85/105)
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
    # < 3 traced cap1 pairs -> the detected n_cap is preserved (not 1).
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

    # Delete the selected (dragged) polygon: the ring-1 pair vanishes
    # and ring 1 falls back to the circular estimate while cap2 stays.
    dlg.deletePolyButton.click()
    assert all(
        not (q.ring == 1 and q.kind == "cap_inner") for q in dlg._polygons
    )
    p3 = dlg.payload()
    assert p3.ring_bore[0] == pytest.approx(170.0 * pxm, rel=0.05)
    assert p3.ring_bore[1] == pytest.approx(d2 * pxm, rel=1e-3)

    # Clear Ring removes the remaining cap2 polygons of the active ring.
    dlg.polyRingCombo.setCurrentText("cap2")
    dlg.clearRingButton.click()
    assert not dlg._polygons
    dlg.close()


def test_sem_inspector_zoom_preserved_across_edits(qapp) -> None:
    """xlim/ylim survive tracing, vertex drag / insert / delete and
    circle rim drags; only Reset View re-frames the canvas."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img, calibration=ScaleCalibration(2e-6), stage="cane",
        nested=1,
    )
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
    dlg.close()


def test_sem_inspector_double_click_never_closes(qapp) -> None:
    """Rapid double-clicks append vertices; they never close a polygon."""
    img = _sem_two_ring_image()
    dlg = SemInspectorDialog(
        image=img, calibration=ScaleCalibration(2e-6), stage="cane",
        nested=1,
    )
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
    dlg.close()


def test_sem_inspector_auto_select_reference(qapp) -> None:
    """Auto Select populates editable polygons from a real cane image."""
    ref = Path(__file__).resolve().parents[1] / "reference" / "cane_image.png"
    if not ref.is_file():
        pytest.skip("reference/cane_image.png not available")
    rgb = load_microscope_rgb(ref)
    dlg = SemInspectorDialog(image=None, rgb=rgb, stage="cane")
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
    dlg.close()


# ---------------------------------------------------------------------------
# A10: no-wheel input guard, factor sliders & enlarged diagrams
# ---------------------------------------------------------------------------


def _wheel_event(widget: QWidget, angle_dy: int = -120) -> QWheelEvent:
    """A wheel event centred on ``widget`` (Qt6 constructor)."""
    return QWheelEvent(
        QPointF(widget.width() / 2.0, widget.height() / 2.0),
        QPointF(120.0, 120.0),
        QPoint(0, 0),
        QPoint(0, angle_dy),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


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
    qapp.processEvents()
    bar = area.verticalScrollBar()
    bar.setValue(0)
    assert bar.maximum() > 0

    for widget in (spin, dspin, combo, slider):
        QApplication.sendEvent(widget, _wheel_event(widget))  # unfocused
        qapp.processEvents()
        widget.setFocus()  # focused: the guard is focus-independent
        qapp.processEvents()
        QApplication.sendEvent(widget, _wheel_event(widget))
        qapp.processEvents()
    assert spin.value() == 5
    assert dspin.value() == 5.0
    assert combo.currentIndex() == 0
    assert slider.value() == 5
    # The swallowed events were forwarded to the enclosing scroll area.
    assert bar.value() > 0
    area.close()


def test_scaling_factor_slider_sync(qapp) -> None:
    """Slider <-> edit sync, live recompute, no out-of-range clobber."""
    win = MainWindow()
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
    win.close()


def test_scaling_sce_slider_gating(qapp) -> None:
    """nestedSpinBox gates the S_ce slider rows like the edits."""
    win = MainWindow()
    s = win.scaling_tab
    s.nestedSpinBox.setValue(3)
    assert all(sl.isEnabled() for sl in s.sceSliders)
    s.nestedSpinBox.setValue(1)
    assert s.sceSliders[0].isEnabled()
    assert not s.sceSliders[1].isEnabled()
    assert not s.sceSliders[2].isEnabled()
    win.close()


def test_scaling_right_pane_scroll_and_titles(qapp) -> None:
    """Right pane is scrollable; canvas titles never clip the figure."""
    win = MainWindow()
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
    win.close()


def test_scaling_cross_section_wheel_scrolls_right_pane(qapp) -> None:
    """Plain wheel over the cane canvas scrolls the right pane.

    Neutral-mode wheel is forwarded to ``rightScroll`` (plot limits and
    ``_user_zoomed`` untouched); Ctrl+Wheel still zooms the plot without
    scrolling the pane.
    """
    win = MainWindow()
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
        s.caneCanvas.canvas, _wheel_event(s.caneCanvas.canvas)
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
    win.close()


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


def test_scaling_tab_canvas_axis_scales(qapp) -> None:
    """Cane / fiber schematics carry unit-accurate axis scales.

    Fixed per-section units: the cane schematic renders in mm, the
    final-fiber schematic in µm.
    """
    win = MainWindow()
    s = win.scaling_tab
    assert s._result is not None
    _assert_scaled_axes(s.caneCanvas, "mm", s._result.stages["E"].OD_j)
    _assert_scaled_axes(s.fiberCanvas, "µm", s._result.stages["I"].OD_j)
    win.close()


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


def test_scaling_tab_canvas_labels_never_clip(qapp) -> None:
    """Title, axis labels and in-range ticks stay inside the figure."""
    import logging

    win = MainWindow()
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
    win.close()


# ---------------------------------------------------------------------------
# A11: cane/jacket overlap feasibility, back-calc UX & canvas interactivity
# ---------------------------------------------------------------------------


def test_scaling_tab_cane_overlaps_jacket(qapp) -> None:
    """OD_c > ID_j flips the badges, status and renders the collision."""
    win = MainWindow()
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
    win.close()


def test_scaling_backcalc_hides_submode_and_reorders(qapp) -> None:
    """Back-calc hides the sub-mode row and leads with the fiber box."""
    win = MainWindow()
    s = win.scaling_tab

    def order(boxes):
        return [s.left_layout.indexOf(b) for b in boxes]

    # Forward mode: cane < jacket < factors < fiber, above the stack.
    fwd = order((s.caneBox, s.jacketBox, s.factorsBox, s.fiberBox))
    assert fwd == sorted(fwd)
    assert all(i >= 0 for i in fwd)

    s.modeCombo.setCurrentText(MODE_BACKCALC)
    qapp.processEvents()
    assert s.subModeCombo.isHidden()
    assert s.tSleeveEdit.isHidden()
    assert s.subModeCombo.currentText() == SUBMODE_FIXED_JACKET
    back = order((s.fiberBox, s.factorsBox, s.jacketBox, s.caneBox))
    assert back == sorted(back)
    assert back[0] < s.left_layout.indexOf(s.stackBox)
    # The pinned FIXED_JACKET back-calculation still recovers a
    # consistent preset cane.
    assert s._result is not None
    assert s._result.feasibility.all_ok

    s.modeCombo.setCurrentText(MODE_FORWARD)
    qapp.processEvents()
    fwd = order((s.caneBox, s.jacketBox, s.factorsBox, s.fiberBox))
    assert fwd == sorted(fwd)
    win.close()


def test_scaling_tab_has_no_backcalc_button(qapp) -> None:
    """The redundant 'Solve Back-Calc' button is gone (live recompute)."""
    win = MainWindow()
    s = win.scaling_tab
    assert isinstance(s, ScalingTab)
    assert not hasattr(s, "backcalcButton")
    win.close()


def test_scaling_tab_simplified_controls_and_fixed_units(qapp) -> None:
    """Preset / unit / fiber-SEM / stack-spec selectors are gone; the
    startup defaults load in fixed per-section units (mm / µm)."""
    win = MainWindow()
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
    win.close()


def test_scaling_backcalc_gates_sj_controls(qapp) -> None:
    """Back-calc disables S_j (auto-computed); Forward re-enables it."""
    win = MainWindow()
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
    win.close()


def test_stage_table_descriptive_headers(qapp) -> None:
    """Stage table E-I headers are two-line, descriptive and tipped."""
    win = MainWindow()
    s = win.scaling_tab
    for col, prefix in enumerate(("E:", "F:", "G:", "H:", "I:"), 1):
        item = s.stageTable.horizontalHeaderItem(col)
        assert item is not None
        text = item.text()
        assert text.startswith(prefix)
        assert "\n" in text  # two-line header, not a bare single letter
        assert item.toolTip()
    assert s.stageTable.horizontalHeader().minimumHeight() >= 40
    win.close()


def test_cross_section_capillary_walls_are_wedges(qapp) -> None:
    """Capillary walls render as true data-coordinate Wedge annuli."""
    win = MainWindow()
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
    win.close()


def test_cross_section_canvas_zoom_controls(qapp) -> None:
    """+/- zoom, user-zoom persistence and Reset restore defaults."""
    win = MainWindow()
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
    win.close()


def test_scaling_cross_section_hover_does_not_resize_canvases(
    qapp,
) -> None:
    """Hover coordinate readout changes never resize the canvases.

    The ``coordLabel`` is horizontally ignored / vertically fixed with
    no word wrap, so its (monospaced, fixed-decimal) text changes
    cannot push the nav row height or the Matplotlib canvas geometry
    at the canonical 1280x800 window size.
    """
    win = MainWindow()
    win.resize(1280, 800)
    win.show()
    qapp.processEvents()
    try:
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
    finally:
        win.close()


def test_asset_paths_absolute_from_any_cwd(
    qapp, tmp_path, monkeypatch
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
    win = MainWindow(config_path=tmp_path / "cfg.json")
    assert not win.windowIcon().isNull()
    win.close()


# ---------------------------------------------------------------------------
# A8.5: cane & stack parameter table (right pane, below the schematics)
# ---------------------------------------------------------------------------


def _cs_labels(s: ScalingTab) -> list[str]:
    """Row labels of the Cane & Stack parameter table."""
    table = s.caneStackTable
    return [table.item(r, 0).text() for r in range(table.rowCount())]


def test_scaling_cane_stack_table_layout_and_headers(qapp) -> None:
    """The comparison table sits in the right scroll pane, directly
    below the two schematics, with the three expected columns."""
    win = MainWindow()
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
    win.close()


def test_scaling_cane_stack_table_forward_populates(qapp) -> None:
    """'Cane -> Stack' fills every Stack / Cane column and the meta
    line (direction + S_stack / S_ie,st / S_ce,st)."""
    win = MainWindow()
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
    win.close()


def test_scaling_cane_stack_table_fixed_mm_units(qapp) -> None:
    """The comparison table always renders lengths in mm (fixed unit,
    no global toggle) while the ID/OD ratios stay dimensionless."""
    win = MainWindow()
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
    win.close()


def test_scaling_cane_stack_table_nested_reset(qapp) -> None:
    """A ring-count change drops the stale stack snapshot and re-shows
    the '--' placeholder rows and the populate hint."""
    win = MainWindow()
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
    win.close()


# ---------------------------------------------------------------------------
# A12: update dialog (menu/toolbar wiring, no startup network calls)
# ---------------------------------------------------------------------------


def test_main_window_startup_makes_zero_network_calls(
    qapp, monkeypatch
) -> None:
    """Constructing the main window never touches the network."""
    calls: list = []

    def _record(*args, **kwargs):
        calls.append(args)

    monkeypatch.setattr(urllib.request, "urlopen", _record)
    win = MainWindow()
    try:
        assert win.windowTitle() == "HARF Drawing Simulation Workstation"
        # The status-bar permanent widget carries the version.
        assert win.version_label.text() == f"v{updater.get_app_version()}"
    finally:
        win.close()
    assert calls == []


def test_update_action_on_toolbar_and_help_menu(qapp) -> None:
    """"Check for Updates..." lives on the Main toolbar and Help menu."""
    win = MainWindow()
    try:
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
    finally:
        win.close()


def test_update_dialog_open_close_with_mocked_fetch(
    qapp, monkeypatch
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
    win = MainWindow()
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
        win.close()


def test_dialogs_package_exports_update_dialog() -> None:
    from app.dialogs import UpdateDialog as ReExported
    from app.dialogs.update_dialog import UpdateDialog as Direct

    assert ReExported is Direct
