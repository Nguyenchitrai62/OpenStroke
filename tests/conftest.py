"""Shared test isolation."""
import os

import pytest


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
