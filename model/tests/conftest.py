import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True
P3 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(P3))

import p3data  # noqa: E402  (installs the file-access guard)


@pytest.fixture(scope="session")
def bundle():
    return p3data.load_bundle("val")


@pytest.fixture(scope="session")
def ctx():
    """Features, item similarity and cached branch scores for all validation questions."""
    import run_validation
    return run_validation.prepare()
