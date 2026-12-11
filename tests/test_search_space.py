from __future__ import annotations

import numpy as np
import pytest

from petrou import InvalidSearchSpaceError, SearchSpace, VariableDef


@pytest.fixture
def space() -> SearchSpace:
    return SearchSpace([
        {"name": "q", "type": "float", "bounds": (0.01, 3.0), "step": 0.05},
        {"name": "t", "type": "int",   "bounds": (1, 254),    "step": 5},
    ])


@pytest.mark.parametrize(
    "bad",
    [
        {"name": "x", "type": "complex", "bounds": (0, 1), "step": 0.1},
        {"name": "x", "type": "float", "bounds": (1, 1), "step": 0.1},
        {"name": "x", "type": "float", "bounds": (2, 1), "step": 0.1},
        {"name": "x", "type": "float", "bounds": (0, 1), "step": 0.0},
        {"name": "x", "type": "float", "bounds": (0, 1)},  # missing step
    ],
)
def test_invalid_variable_rejected(bad):
    with pytest.raises(InvalidSearchSpaceError):
        SearchSpace([bad])


def test_empty_and_wrong_type_rejected():
    with pytest.raises(InvalidSearchSpaceError):
        SearchSpace([])
    with pytest.raises(InvalidSearchSpaceError):
        SearchSpace([("x", "float", (0, 1), 0.1)])


def test_accepts_variabledef():
    sp = SearchSpace([VariableDef("x", "float", (0.0, 1.0), 0.1)])
    assert len(sp) == sp.ndim == 1


def test_initial_state_in_bounds_and_int_rounded(space, rng):
    for _ in range(200):
        s = space.initial_state(rng)
        assert space.contains(s)
        assert s[1] == np.round(s[1])


def test_neighbour_int_always_moves_and_stays_in_bounds(space, rng):
    s = np.array([1.0, 127.0])
    for _ in range(500):
        n = space.neighbour(s, rng)
        assert space.contains(n)
        assert n[1] != s[1]
        assert n[1] == np.round(n[1])


def test_neighbour_single_perturbs_one_dim(space, rng):
    s = np.array([1.0, 127.0])
    for _ in range(100):
        n = space.neighbour(s, rng, perturbation="single")
        assert int(np.sum(n != s)) <= 1


def test_decode_types(space):
    dec = space.decode(np.array([1.52, 126.6]))
    assert dec == {"q": 1.52, "t": 127}
    assert isinstance(dec["t"], int)
    assert space.decode_value(np.array([1.52, 126.6]), "t") == 127
    with pytest.raises(KeyError):
        space.decode_value(np.array([1.0, 1.0]), "nope")


def test_clip_returns_copy(space):
    s = np.array([-5.0, 999.0])
    c = space.clip(s)
    np.testing.assert_array_equal(c, [0.01, 254.0])
    assert s[0] == -5.0
