"""
petrou.optimization.de
=======================
Differential Evolution — population-based, SearchSpace-native.

Classical DE/rand/1/bin (Storn & Price, 1997), the variant used by
Rahnamayan, Tizhoosh & Salama, "Image Thresholding Using Differential
Evolution", 2006, to optimize per-region thresholding levels. Only the
optimizer is adopted here — the paper's own fitness function (pixel-wise
dissimilarity between the grey-level and binarized image) is specific to
its own thresholding scheme and is not one of the criteria in
:mod:`petrou.objectives`; any criterion in this library can be dropped into
this optimizer the same way as SA, PSO, PSOLF, or HHO.

Each generation, every individual gets a mutant built from three other,
distinct population members: ``V = X_r1 + F*(X_r2 - X_r3)``. A binomial
crossover mixes the mutant into a trial vector against the target
individual, and the trial replaces the target only if it scores at least
as well — greedy, one-to-one selection, no global replacement step.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from petrou.optimization.search_space import SearchSpace

__all__ = ["differential_evolution"]


def differential_evolution(
    objective_fn: Callable[[np.ndarray], float],
    search_space: SearchSpace,
    *,
    population_size: int = 40,
    F: float = 0.9,
    Cr: float = 0.9,
    max_iter: int = 100,
    maximize: bool = True,
    random_state: int | None = None,
    return_history: bool = False,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, list[dict]]:
    """
    Differential Evolution (DE/rand/1/bin).

    Parameters
    ----------
    objective_fn : Callable[[np.ndarray], float]
        Function to optimize. Receives the raw ``float64`` state vector.
    search_space : SearchSpace
        Defines bounds, types, and step sizes for every variable. Only
        ``lower``/``upper``/``initial_state``/``clip`` are used — mutation
        and crossover operate in continuous space regardless of declared
        variable type, matching every other population-based optimizer here.
    population_size : int
        Number of individuals ``Np``. Rahnamayan et al.: 40. Must be at
        least 4 (three distinct donors plus the target).
    F : float
        Differential weight amplifying the donor difference, conventionally
        in ``[0, 2]``. Rahnamayan et al.: 0.9.
    Cr : float
        Binomial crossover probability, in ``(0, 1)``. Rahnamayan et al.: 0.9.
    max_iter : int
        Number of generations.
    maximize : bool
        ``True`` to maximise ``objective_fn``, ``False`` to minimise.
    random_state : int or None
        Seed for reproducibility.
    return_history : bool
        When ``True``, also return a convergence trace as a list of dicts
        ``[{"iter": int, "best": float}, ...]``.

    Returns
    -------
    best_state : np.ndarray, shape (ndim,)
        Raw float64 vector of the best individual found.
        Decode with ``search_space.decode(best_state)``.
    best_score : float
    history : list[dict]
        Only returned when ``return_history=True``.

    Examples
    --------
    >>> from petrou.optimization import SearchSpace, differential_evolution
    >>> space = SearchSpace([{"name": "x", "type": "float", "bounds": (-5.0, 5.0), "step": 0.1}])
    >>> best, score = differential_evolution(
    ...     lambda s: -(s[0] ** 2), space, population_size=20, max_iter=100,
    ...     maximize=True, random_state=0,
    ... )
    >>> space.decode(best)
    {"x": 0.0}
    """
    if population_size < 4:
        raise ValueError("population_size must be at least 4 for DE/rand/1/bin.")

    rng = np.random.default_rng(random_state)
    ndim = search_space.ndim

    def is_better(a: float, b: float) -> bool:
        return a > b if maximize else a < b

    pop = np.stack([search_space.initial_state(rng) for _ in range(population_size)])
    scores = np.array([objective_fn(ind) for ind in pop])

    best_idx = int(np.argmax(scores) if maximize else np.argmin(scores))
    best_state = pop[best_idx].copy()
    best_score = float(scores[best_idx])
    history: list[dict] = []

    for it in range(max_iter):
        for i in range(population_size):
            donors = rng.choice(
                [j for j in range(population_size) if j != i], size=3, replace=False
            )
            r1, r2, r3 = pop[donors[0]], pop[donors[1]], pop[donors[2]]
            mutant = search_space.clip(r1 + F * (r2 - r3))

            trial = pop[i].copy()
            cross_mask = rng.random(ndim) <= Cr
            j_rand = rng.integers(ndim)          # guarantee at least one mutated dim
            cross_mask[j_rand] = True
            trial[cross_mask] = mutant[cross_mask]

            trial_score = objective_fn(trial)
            if is_better(trial_score, scores[i]):
                pop[i] = trial
                scores[i] = trial_score
                if is_better(trial_score, best_score):
                    best_state = trial.copy()
                    best_score = float(trial_score)

        if return_history:
            history.append({"iter": it, "best": best_score})

    if return_history:
        return best_state, best_score, history
    return best_state, best_score
