from copy import deepcopy

import pytest

from model import DEFAULT_VALUES


@pytest.fixture
def base_snapshot():
    return deepcopy(DEFAULT_VALUES)


@pytest.fixture
def owner_snapshot(base_snapshot):
    s = deepcopy(base_snapshot)
    s["perspective"] = "Shipowner / Vessel Operator"
    return s


@pytest.fixture
def charterer_snapshot(base_snapshot):
    s = deepcopy(base_snapshot)
    s["perspective"] = "Cargo Owner / Charterer (CIF View)"
    return s
