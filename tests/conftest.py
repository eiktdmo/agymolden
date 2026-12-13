import gc
import os
import sys

# Run Qt without a display (CI, SSH, headless machines).
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest


def _cleanup_qt_state(close_toplevel: bool = False) -> None:
    if "PyQt6.QtWidgets" not in sys.modules:
        return
    from PyQt6 import QtCore, QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        return
    if close_toplevel:
        for w in list(app.topLevelWidgets()):
            try:
                w.close()
                w.deleteLater()
            except RuntimeError:
                pass
    app.processEvents()
    QtCore.QCoreApplication.sendPostedEvents(None, QtCore.QEvent.Type.DeferredDelete)
    gc.collect()
    app.processEvents()


@pytest.fixture(autouse=True)
def _synchronous_jobs(monkeypatch):
    """Run background jobs inline so tests see results immediately.

    Tests of the real threading use the ``threaded_jobs`` fixture instead.
    """
    from agymolden import workers

    monkeypatch.setattr(workers, "SYNCHRONOUS", True)


@pytest.fixture(autouse=True)
def _qt_post_test_cleanup():
    """Flush Qt deferred deletions and cyclic GC between tests to prevent offscreen SIP teardown segfaults."""
    yield
    _cleanup_qt_state(close_toplevel=False)


@pytest.fixture
def threaded_jobs(monkeypatch):
    from agymolden import workers

    monkeypatch.setattr(workers, "SYNCHRONOUS", False)


@pytest.fixture(scope="session")
def qapp():
    from PyQt6 import QtWidgets

    app = QtWidgets.QApplication.instance()
    if app is None:
        app = QtWidgets.QApplication([])
    yield app
    _cleanup_qt_state(close_toplevel=True)


def pytest_sessionfinish(session, exitstatus):
    _cleanup_qt_state(close_toplevel=True)
