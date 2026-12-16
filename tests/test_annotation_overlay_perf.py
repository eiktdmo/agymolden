"""Regression test ensuring AnnotationOverlay caches committed strokes during active pen drawing."""

import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PyQt6 import QtCore, QtGui, QtWidgets

from agymolden.annotation_overlay import AnnotationOverlay, AnnotationStroke


def test_pen_drawing_reuses_committed_stroke_cache():
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
    parent = QtWidgets.QWidget()
    parent.resize(800, 600)
    overlay = AnnotationOverlay(parent)
    overlay.resize(800, 600)
    parent.show()
    overlay.show()

    for i in range(20):
        overlay._strokes.append(
            AnnotationStroke(
                tool="pen",
                color=QtGui.QColor("#ef4444"),
                base_width=3.0,
                points=[(QtCore.QPointF(10.0 + i, 10.0), 0.6), (QtCore.QPointF(50.0 + i, 50.0), 0.6)],
            )
        )

    overlay.set_drawing_enabled(True)
    overlay._begin_stroke(QtCore.QPointF(100.0, 100.0), pressure=0.6)
    overlay.paintEvent(QtGui.QPaintEvent(overlay.rect()))
    cache_first = overlay._stroke_cache
    assert cache_first is not None

    overlay._extend_stroke(QtCore.QPointF(110.0, 110.0), pressure=0.6)
    overlay.paintEvent(QtGui.QPaintEvent(overlay.rect()))
    assert overlay._stroke_cache is cache_first
    app.processEvents()
