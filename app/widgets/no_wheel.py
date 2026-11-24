"""Application-wide wheel-event guard for compact input widgets.

Accidental trackpad / mouse-wheel scrolling over a ``QSpinBox``,
``QDoubleSpinBox``, ``QComboBox`` or ``QSlider`` must never change an
input value (the workstation hosts dozens of them inside scrollable
columns).  :class:`NoWheelEventFilter` is installed once per
:class:`QApplication` and intercepts ``QEvent.Type.Wheel`` on those
widgets *regardless of focus state*:

* the nearest ancestor ``QAbstractScrollArea`` (if any) receives a
  forwarded copy of the event on its ``viewport()`` so page scrolling
  keeps working while the pointer is over an input widget,
* the original event is always swallowed (filter returns ``True``) so
  the input widget itself never sees it.
"""

from __future__ import annotations

from PySide6.QtCore import QCoreApplication, QEvent, QObject, QPointF
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import (
    QAbstractScrollArea,
    QAbstractSpinBox,
    QApplication,
    QComboBox,
    QSlider,
)

__all__ = ["NoWheelEventFilter", "install_no_wheel_filter"]

# Attribute set on QApplication.instance() holding the live filter (a
# plain Python reference so PySide6 never garbage-collects it).
_FILTER_ATTR = "_harf_no_wheel_filter"


class NoWheelEventFilter(QObject):
    """Swallow wheel events aimed at value-changing input widgets."""

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        # Re-entry guard: a forwarded wheel event delivered to a scroll
        # area viewport must not be intercepted (nor re-forwarded).
        self._forwarding = False

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if self._forwarding or event.type() != QEvent.Type.Wheel:
            return False
        if not isinstance(event, QWheelEvent):
            return False
        if not isinstance(
            watched, (QAbstractSpinBox, QComboBox, QSlider)
        ):
            return False
        self._forward_to_scroll_area(watched, event)
        return True

    def _forward_to_scroll_area(
        self, watched: QObject, event: QEvent
    ) -> None:
        """Re-post the wheel event to the enclosing scroll area, if any."""
        wheel = event  # QEvent typed as QWheelEvent at this point
        area = None
        parent = watched.parentWidget()
        while parent is not None:
            if isinstance(parent, QAbstractScrollArea):
                area = parent
                break
            parent = parent.parentWidget()
        if area is None:
            return
        viewport = area.viewport()
        # Map local -> global -> viewport coordinates so the target
        # scroll area behaves exactly as if the user had scrolled over
        # it directly.
        local = wheel.position()
        global_pos = watched.mapToGlobal(local.toPoint())
        view_pos = viewport.mapFromGlobal(global_pos)
        forwarded = QWheelEvent(
            QPointF(view_pos),
            QPointF(global_pos),
            wheel.pixelDelta(),
            wheel.angleDelta(),
            wheel.buttons(),
            wheel.modifiers(),
            wheel.phase(),
            wheel.inverted(),
        )
        self._forwarding = True
        try:
            QCoreApplication.sendEvent(viewport, forwarded)
        finally:
            self._forwarding = False


def install_no_wheel_filter(
    app: QApplication | None = None,
) -> NoWheelEventFilter | None:
    """Install the global no-wheel filter once; idempotent.

    Keeps a Python reference to the filter on the application object so
    PySide6 never garbage-collects it.  Returns the live filter (or the
    already-installed one), or ``None`` when no QApplication exists.
    """
    app = app or QApplication.instance()
    if app is None:
        return None
    existing = getattr(app, _FILTER_ATTR, None)
    if isinstance(existing, NoWheelEventFilter):
        return existing
    filt = NoWheelEventFilter(app)
    app.installEventFilter(filt)
    setattr(app, _FILTER_ATTR, filt)
    return filt
