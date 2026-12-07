"""Shared test isolation and bounded temp-directory cleanup."""
import gc
import os
import shutil
from pathlib import Path

import pytest


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    setattr(item, f"_rep_{rep.when}", rep)


@pytest.fixture(autouse=True)
def _cleanup_passed_tmp_path(request):
    """Delete ``tmp_path`` contents right after each passing test so multi-checkpoint runs
    (e.g. ``test_v2.py``) never accumulate gigabytes in ``%TEMP%`` during a full suite."""
    yield
    if "tmp_path" not in request.fixturenames:
        return
    rep_call = getattr(request.node, "_rep_call", None)
    if rep_call is not None and rep_call.failed:
        return
    tp = request.node.funcargs.get("tmp_path")
    if not isinstance(tp, Path) or not tp.exists():
        return
    gc.collect()
    for child in list(tp.iterdir()):
        try:
            if child.is_dir() and not child.is_symlink():
                shutil.rmtree(child, ignore_errors=True)
            else:
                child.unlink(missing_ok=True)
        except OSError:
            pass


@pytest.fixture(autouse=True)
def _isolate_ribbon_setting():
    """F279: training sets the ribbon canonicalizer process-wide (``OPENSTROKE_RIBBON_CANON``) for its worker processes;
    restore it after every test so an in-process training test cannot change how later tests read pages."""
    old = os.environ.get("OPENSTROKE_RIBBON_CANON")
    yield
    if old is None:
        os.environ.pop("OPENSTROKE_RIBBON_CANON", None)
    else:
        os.environ["OPENSTROKE_RIBBON_CANON"] = old
