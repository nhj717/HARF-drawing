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

The coordinate-mapping / forwarding itself lives in the public
:func:`forward_wheel_to_scroll_area` helper so any widget that must
hand plain wheel events to an enclosing scroll area (e.g.
:class:`~app.widgets.cross_section_canvas.CrossSectionCanvas`) reuses
the exact same code path with zero duplication.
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
    QWidget,
)

__all__ = [
    "NoWheelEventFilter",
    "forward_wheel_to_scroll_area",
    "install_no_wheel_filter",
]

# Attribute set on QApplication.instance() holding the live filter (a
# plain Python reference so PySide6 never garbage-collects it).
_FILTER_ATTR = "_harf_no_wheel_filter"

# Re-entry guard shared by forward_wheel_to_scroll_area(): a forwarded
# wheel event delivered to a scroll-area viewport must not be
# intercepted (nor re-forwarded) while in flight.
_forwarding = False


def forward_wheel_to_scroll_area(
    watched: QWidget, wheel: QWheelEvent
) -> bool:
    """Re-post ``wheel`` to the enclosing scroll area, if any.

    Maps local -> global -> viewport coordinates so the target scroll
    area behaves exactly as if the user had scrolled over it directly.
    Returns ``True`` when an ancestor ``QAbstractScrollArea`` exists and
    the forwarded event was dispatched to its viewport, ``False``
    otherwise (no ancestor scroll area, or a re-entrant call).
    """
    global _forwarding
    if _forwarding:
        return False
    area = None
    parent = watched.parentWidget()
    while parent is not None:
        if isinstance(parent, QAbstractScrollArea):
            area = parent
            break
        parent = parent.parentWidget()
    if area is None:
        return False
    viewport = area.viewport()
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
    _forwarding = True
    try:
        QCoreApplication.sendEvent(viewport, forwarded)
    finally:
        _forwarding = False
    return True


class NoWheelEventFilter(QObject):
    """Swallow wheel events aimed at value-changing input widgets."""

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if _forwarding or event.type() != QEvent.Type.Wheel:
            return False
        if not isinstance(event, QWheelEvent):
            return False
        if not isinstance(
            watched, (QAbstractSpinBox, QComboBox, QSlider)
        ):
            return False
        forward_wheel_to_scroll_area(watched, event)
        # Always swallow: a value-changing control must never react to
        # the wheel, even when no ancestor scroll area exists.
        return True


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
