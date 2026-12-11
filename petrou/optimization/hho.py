"""
petrou.optimization.hho
========================
Harris Hawks Optimization — population-based, SearchSpace-native.

Unlike the PSO family, hawks have no velocity, no inertia weight, and no
personal-best memory — only the swarm's current mean position and the
position of the best solution found so far (the "rabbit"). That makes this
a function-style optimizer, following ``simulated_annealing`` and the
Differential Evolution pattern rather than ``SwarmOptimizer``.

Each generation runs in two phases, the same shape as every other
population-based optimizer in petrou: evaluate the current population and
update the rabbit, then move every hawk using the now-fixed rabbit and
mean position for that generation.

A hawk's move is chosen by its escaping-energy estimate ``E`` and two coin
flips (``q`` for exploration, ``r`` for exploitation), giving four
exploitation regimes: soft besiege, hard besiege, and their two
progressive-rapid-dive variants, which fall back to a Levy-flight step
(Mantegna's algorithm, shared with ``PSOLF``) when the direct move doesn't
improve on the hawk's current fitness. Heidari et al., "Harris hawks
optimization: Algorithm and applications", Future Generation Computer
Systems, 2019.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from petrou.optimization._levy import mantegna_levy_step
from petrou.optimization.search_space import SearchSpace

__all__ = ["harris_hawks_optimization"]


def harris_hawks_optimization(
    objective_fn: Callable[[np.ndarray], float],
    search_space: SearchSpace,
    *,
    population_size: int = 50,
    max_iter: int = 1000,
    beta: float = 1.5,
    maximize: bool = True,
    random_state: int | None = None,
    return_history: bool = False,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, list[dict]]:
    """
    Harris Hawks Optimization.

    Parameters
    ----------
    objective_fn : Callable[[np.ndarray], float]
        Function to optimize. Receives the raw ``float64`` state vector.
    search_space : SearchSpace
        Defines bounds, types, and step sizes for every variable. Only
        ``lower``/``upper``/``initial_state``/``clip`` are used — Levy
        steps are continuous regardless of declared variable type.
    population_size : int
        Number of hawks. Heidari's default: 50.
    max_iter : int
        Number of generations. Heidari's default: 1000.
    beta : float
        Levy stability index for Mantegna's algorithm, ``0 < beta <= 2``.
        Heidari: ``1.5``.
    maximize : bool
        ``True`` to maximise ``objective_fn``, ``False`` to minimise.
    random_state : int or None
        Seed for reproducibility.
    return_history : bool
        When ``True``, also return a convergence trace as a list of dicts
        ``[{"iter": int, "best": float}, ...]``.

    Returns
    -------
    rabbit_position : np.ndarray, shape (ndim,)
        Raw float64 vector of the best state found (the "rabbit").
        Decode with ``search_space.decode(rabbit_position)``.
    rabbit_score : float
    history : list[dict]
        Only returned when ``return_history=True``.

    Examples
    --------
    >>> from petrou.optimization import SearchSpace, harris_hawks_optimization
    >>> space = SearchSpace([{"name": "x", "type": "float", "bounds": (-5.0, 5.0), "step": 0.1}])
    >>> pos, score = harris_hawks_optimization(
    ...     lambda s: -(s[0] ** 2), space, population_size=30, max_iter=200,
    ...     maximize=True, random_state=0,
    ... )
    >>> space.decode(pos)
    {"x": 0.0}
    """
    if population_size < 1:
        raise ValueError(f"population_size must be ≥ 1, got {population_size}.")
    if max_iter < 1:
        raise ValueError(f"max_iter must be ≥ 1, got {max_iter}.")

    rng = np.random.default_rng(random_state)
    lower, upper = search_space.lower, search_space.upper
    ndim = search_space.ndim

    def is_better(a: float, b: float) -> bool:
        return a > b if maximize else a < b

    pop = np.stack([search_space.initial_state(rng) for _ in range(population_size)])
    scores = np.empty(population_size)
    rabbit_position: np.ndarray | None = None
    rabbit_score = -np.inf if maximize else np.inf
    history: list[dict] = []

    for t in range(max_iter):
        # Phase 1: evaluate the current perches, track the rabbit (best-so-far).
        for i in range(population_size):
            scores[i] = objective_fn(pop[i])
            # `is None` guard: same rationale as SwarmOptimizer.optimize() — a whole
            # generation tied at the -inf/inf sentinel would otherwise leave the rabbit
            # unset forever, since strict is_better() never fires on a tie.
            if rabbit_position is None or is_better(scores[i], rabbit_score):
                rabbit_position = pop[i].copy()
                rabbit_score = float(scores[i])

        mean_position = pop.mean(axis=0)

        # Phase 2: every hawk moves, using the rabbit/mean fixed for this generation.
        for i in range(population_size):
            escape_energy = 2.0 * (2.0 * rng.random() - 1.0) * (1.0 - t / max_iter)
            jump_strength = 2.0 * (1.0 - rng.random())

            if abs(escape_energy) >= 1.0:
                new_position = _explore(pop, i, rabbit_position, mean_position, lower, upper, rng)
            else:
                new_position = _exploit(
                    objective_fn, search_space, pop[i], scores[i], rabbit_position, mean_position,
                    escape_energy, jump_strength, beta, ndim, is_better, rng,
                )
            pop[i] = search_space.clip(new_position)

        if return_history:
            history.append({"iter": t, "best": rabbit_score})

    if return_history:
        return rabbit_position, rabbit_score, history
    return rabbit_position, rabbit_score


def _explore(pop, i, rabbit_position, mean_position, lower, upper, rng) -> np.ndarray:
    """Perch on a random location, waiting to detect the rabbit."""
    if rng.random() >= 0.5:
        x_rand = pop[rng.integers(len(pop))]
        r1, r2 = rng.random(), rng.random()
        return x_rand - r1 * np.abs(x_rand - 2.0 * r2 * pop[i])

    r3, r4 = rng.random(), rng.random()
    return (rabbit_position - mean_position) - r3 * (lower + r4 * (upper - lower))


def _exploit(
    objective_fn, search_space, position, score, rabbit_position, mean_position,
    escape_energy, jump_strength, beta, ndim, is_better, rng,
) -> np.ndarray:
    """Besiege the rabbit — soft or hard, direct or with a progressive rapid dive."""
    r = rng.random()
    delta = rabbit_position - position

    if r >= 0.5 and abs(escape_energy) >= 0.5:
        return delta - escape_energy * np.abs(jump_strength * rabbit_position - position)

    if r >= 0.5:
        return rabbit_position - escape_energy * np.abs(delta)

    pivot = position if abs(escape_energy) >= 0.5 else mean_position
    y = search_space.clip(rabbit_position - escape_energy * np.abs(jump_strength * rabbit_position - pivot))
    if is_better(objective_fn(y), score):
        return y

    z = search_space.clip(y + rng.random(ndim) * mantegna_levy_step(beta, rng, size=ndim))
    return z if is_better(objective_fn(z), score) else position
