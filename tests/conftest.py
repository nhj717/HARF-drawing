"""Shared pytest fixtures and offscreen Qt teardown helpers."""

from __future__ import annotations

import gc
import os
import time

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import matplotlib.pyplot as plt
import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication, QWidget

from app.main_window import MainWindow
from src.models import SimulationResult, default_simulation_inputs
from src.solvers import run_direct_simulation


@pytest.fixture(scope="session")
def qapp() -> QApplication:
    """Session-wide QApplication with deterministic Matplotlib/Qt cleanup."""
    app = QApplication.instance() or QApplication(["test-harf"])
    yield app
    plt.close("all")
    app.processEvents()
    gc.collect()
    app.processEvents()


@pytest.fixture()
def window(qapp: QApplication) -> MainWindow:
    """Fresh MainWindow closed and scheduled for deletion on teardown."""
    win = MainWindow()
    yield win
    cleanup_widget(qapp, win)


@pytest.fixture()
def make_window(qapp: QApplication):
    """Factory for throwaway MainWindow instances cleaned up on teardown."""
    created: list[MainWindow] = []

    def _factory(config_path=None) -> MainWindow:
        win = MainWindow(config_path=config_path)
        created.append(win)
        return win

    yield _factory
    for win in reversed(created):
        win.close()
        win.deleteLater()
    qapp.processEvents()


@pytest.fixture(scope="session")
def success_result() -> SimulationResult:
    """Cached baseline direct simulation result shared across GUI tests."""
    return run_direct_simulation(default_simulation_inputs())


def cleanup_widget(qapp: QApplication, widget: QWidget) -> None:
    """Close, schedule deletion, and flush pending Qt events for a widget."""
    widget.close()
    widget.deleteLater()
    qapp.processEvents()


def wait_for_result(
    qapp: QApplication, tab, timeout_s: float = 60.0
) -> SimulationResult:
    """Pump the event loop until the worker delivers a result."""
    deadline = time.monotonic() + timeout_s
    while tab.result is None and time.monotonic() < deadline:
        qapp.processEvents()
        time.sleep(0.01)
    assert tab.result is not None, "worker never produced a result"
    return tab.result


def wheel_event(widget: QWidget, angle_dy: int = -120) -> QWheelEvent:
    """Construct a wheel event centred on ``widget`` (Qt6 constructor)."""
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
