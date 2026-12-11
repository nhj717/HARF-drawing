"""Shared Matplotlib canvas lifecycle and deferred-draw helpers."""

from __future__ import annotations

import matplotlib.pyplot as plt

__all__ = ["DeferredMplMixin", "cleanup_mpl_canvas"]


def cleanup_mpl_canvas(widget) -> None:
    """Disconnect Matplotlib callbacks and close the figure/canvas once."""
    if getattr(widget, "_cleaned_up", False):
        return
    widget._cleaned_up = True
    cids = getattr(widget, "_mpl_cids", [])
    for cid in cids:
        widget.canvas.mpl_disconnect(cid)
    cids.clear()
    widget.figure.clear()
    plt.close(widget.figure)
    widget.canvas.close()


class DeferredMplMixin:
    """Defer Matplotlib raster draws while the widget is hidden."""

    def showEvent(self, event) -> None:  # (Qt override)
        """Rasterize pending content when the canvas becomes visible."""
        super().showEvent(event)
        if getattr(self, "_dirty_draw", False):
            self._dirty_draw = False
            self.canvas.draw_idle()

    def _finish_render(self) -> None:
        """Defer the raster draw while hidden (tab-switch lag guard)."""
        if self.isVisible():
            self.canvas.draw_idle()
        else:
            self._dirty_draw = True
