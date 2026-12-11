"""Optimizers on a known landscape: correctness, determinism, and guard rails."""

from __future__ import annotations

import numpy as np
import pytest

import petrou as P
from petrou.optimization._levy import mantegna_levy_step


@pytest.fixture
def space1d():
    return P.SearchSpace([{"name": "x", "type": "float", "bounds": (-5.0, 5.0), "step": 0.2}])


def neg_sphere(s):
    return -float(s[0] ** 2)


def _run(name, fn, space, seed=0, maximize=True):
    if name == "sa":
        return P.simulated_annealing(fn, space, T_init=1.0, max_iter=2000, maximize=maximize, random_state=seed)
    if name == "pso":
        return P.PSO(fn, 20, search_space=space, mode="max" if maximize else "min", seed=seed).optimize(100)
    if name == "psolf":
        return P.PSOLF(fn, 25, search_space=space, mode="max" if maximize else "min", seed=seed).optimize(200)
    if name == "hho":
        return P.harris_hawks_optimization(fn, space, population_size=20, max_iter=100,
                                           maximize=maximize, random_state=seed)
    if name == "de":
        return P.differential_evolution(fn, space, population_size=20, max_iter=100,
                                        maximize=maximize, random_state=seed)
    raise AssertionError(name)


OPTS = ["sa", "pso", "psolf", "hho", "de"]


@pytest.mark.parametrize("name", OPTS)
def test_finds_maximum_of_negative_sphere(name, space1d):
    best, score = _run(name, neg_sphere, space1d)
    assert abs(best[0]) < 0.1
    assert score == pytest.approx(neg_sphere(best))


@pytest.mark.parametrize("name", OPTS)
def test_minimise_mode(name, space1d):
    best, _ = _run(name, lambda s: float(s[0] ** 2), space1d, maximize=False)
    assert abs(best[0]) < 0.1


@pytest.mark.parametrize("name", OPTS)
def test_seeded_runs_are_reproducible(name, space1d):
    a = _run(name, neg_sphere, space1d, seed=7)
    b = _run(name, neg_sphere, space1d, seed=7)
    np.testing.assert_array_equal(a[0], b[0])
    assert a[1] == b[1]


def test_history_is_monotone(space1d):
    *_, hist_sa = P.simulated_annealing(neg_sphere, space1d, random_state=0, return_history=True)
    *_, hist_pso = P.PSO(neg_sphere, 10, search_space=space1d, seed=0).optimize(30, return_history=True)
    for hist in (hist_sa, hist_pso):
        best = [h["best"] for h in hist]
        assert best == sorted(best)


def test_exhaustive_is_half_open():
    seen = []
    t, score = P.exhaustive_search(lambda t: seen.append(t) or -abs(t - 100), (95, 105))
    assert seen == list(range(95, 105))
    assert (t, score) == (100, 0)
    t, _ = P.exhaustive_search(lambda t: t, (0, 10), maximize=False)
    assert t == 0


def test_sa_wraps_failing_objective(space1d):
    def boom(_):
        raise ZeroDivisionError("x")

    with pytest.raises(P.OptimizationError):
        P.simulated_annealing(boom, space1d)


def test_de_needs_four_individuals(space1d):
    with pytest.raises(ValueError, match="at least 4"):
        P.differential_evolution(neg_sphere, space1d, population_size=3)


def test_swarm_degenerate_objective_still_returns_a_position(space1d):
    pos, fit = P.PSO(lambda s: -np.inf, 5, search_space=space1d, seed=0).optimize(3)
    assert pos is not None and fit == -np.inf


@pytest.mark.parametrize("kind", ["pso", "hho"])
def test_zero_iterations_rejected(kind, space1d):
    with pytest.raises(ValueError):
        if kind == "pso":
            P.PSO(neg_sphere, 5, search_space=space1d).optimize(0)
        else:
            P.harris_hawks_optimization(neg_sphere, space1d, max_iter=0)


# --------------------------------------------------------------------------- inertia (Marini & Walczak 2015, Table 1)

def test_inertia_registry_builtins_and_errors():
    names = P.InertiaRegistry.list_strategies()
    for n in ("random", "linearly decreasing", "global-local best", "chaotic descending",
              "chaotic random", "psolf"):
        assert n in names
    assert P.InertiaRegistry.get(0.7)(0, 10, None, None, None, None) == 0.7
    assert P.InertiaRegistry.get("  RANDOM ") is P.InertiaRegistry.get("random")
    with pytest.raises(ValueError):
        P.InertiaRegistry.get("nope")
    with pytest.raises(TypeError):
        P.InertiaRegistry.get([0.5])


def test_inertia_formulas_match_marini_table1():
    rng = np.random.default_rng(0)
    get = P.InertiaRegistry.get
    w = [get("random")(0, 10, None, None, None, rng) for _ in range(500)]
    assert 0.5 <= min(w) and max(w) <= 1.0
    lin = get("linearly decreasing")
    assert lin(0, 10, None, None, None, rng) == pytest.approx(0.9)
    assert lin(10, 10, None, None, None, rng) == pytest.approx(0.4)
    psolf = get("psolf")
    assert psolf(0, 10, None, None, None, rng) == pytest.approx(0.9)
    assert psolf(10, 10, None, None, None, rng) == pytest.approx(0.1)

    class _P:
        best_position = np.array([2.0, 0.0])

    gl = get("global-local best")(0, 10, _P, np.array([1.0, 5.0]), 0.0, rng)
    np.testing.assert_allclose(gl, [1.1 - 0.5, 1.1 - 1.0])


# --------------------------------------------------------------------------- Lévy (Mantegna 1994)

def test_mantegna_shapes_and_heavy_tail():
    rng = np.random.default_rng(0)
    assert np.ndim(mantegna_levy_step(1.5, rng)) == 0
    steps = mantegna_levy_step(1.5, rng, size=100_000)
    assert steps.shape == (100_000,)
    assert abs(np.median(steps)) < 1e-3
    # heavy tail: far more extreme values than a Gaussian with the same IQR
    q1, q3 = np.percentile(steps, [25, 75])
    sigma_equiv = (q3 - q1) / 1.349
    assert np.mean(np.abs(steps) > 6 * sigma_equiv) > 1e-3


@pytest.mark.parametrize(
    "kwargs",
    [{"max_iter": 0}, {"markov_length": 0}, {"alpha": 1.0}, {"alpha": 0.0}, {"T_min": 0.0},
     {"T_init": -1.0}, {"T_init": "hot"}],
)
def test_sa_rejects_invalid_schedule(kwargs, space1d):
    with pytest.raises(ValueError):
        P.simulated_annealing(neg_sphere, space1d, **kwargs)


def test_swarm_rejects_bad_construction(space1d):
    with pytest.raises(ValueError):
        P.PSO(neg_sphere, 0, search_space=space1d)
    with pytest.raises(ValueError):
        P.PSOLF(neg_sphere, 5, search_space=space1d, mode="maximise")


# --------------------------------------------------------------------------- Ben-Ameur (2004) T0

def test_auto_initial_temperature_hits_target_acceptance(space1d):
    from petrou.optimization.sa import _initial_temperature, _logsumexp

    rng = np.random.default_rng(0)
    T = _initial_temperature(neg_sphere, space1d, rng, maximize=True, chi0=0.8, n_samples=200,
                             perturbation="independent", k=1.0)
    # re-estimate chi_hat(T) on a fresh sample: should sit near the 0.8 target
    rng = np.random.default_rng(1)
    lo, hi = [], []
    for _ in range(2000):
        s = space1d.initial_state(rng)
        a, b = -neg_sphere(s), -neg_sphere(space1d.neighbour(s, rng))
        if a != b:
            lo.append(min(a, b))
            hi.append(max(a, b))
    chi = np.exp(_logsumexp(-np.array(hi) / T) - _logsumexp(-np.array(lo) / T))
    assert chi == pytest.approx(0.8, abs=0.05)


def test_auto_initial_temperature_scales_with_objective(space1d):
    from petrou.optimization.sa import _initial_temperature

    kw = {"maximize": True, "chi0": 0.8, "n_samples": 100, "perturbation": "independent", "k": 1.0}
    t1 = _initial_temperature(neg_sphere, space1d, np.random.default_rng(0), **kw)
    t1000 = _initial_temperature(lambda s: 1000 * neg_sphere(s), space1d, np.random.default_rng(0), **kw)
    assert t1000 == pytest.approx(1000 * t1, rel=1e-6)


def test_auto_initial_temperature_flat_objective(space1d):
    best, score = P.simulated_annealing(lambda s: 1.0, space1d, T_init="auto", random_state=0)
    assert score == 1.0 and space1d.contains(best)
