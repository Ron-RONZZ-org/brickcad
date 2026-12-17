import os

import pytest

# (a call's answer from the run before: tested in its own processes, test_replay.py; in here every call is worked out)
os.environ.setdefault("BRICKCAD_REPLAY", "0")
from brickcad.ldraw import Library
from brickcad.analysis import Analyzer


@pytest.fixture(scope="session")
def lib():
    return Library()


@pytest.fixture(scope="session")
def analyzer(lib):
    return Analyzer(lib)
