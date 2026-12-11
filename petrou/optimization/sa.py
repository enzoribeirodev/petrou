"""
petrou.optimization.sa
======================
Simulated Annealing — N-dimensional, mixed-type, SearchSpace-native.

The algorithm follows the classical Metropolis–Hastings schedule:
at each step a candidate neighbour is generated via
``search_space.neighbour``, accepted unconditionally when it improves the
objective, or accepted with probability ``exp(Δ / (k·T))`` otherwise.

Because the SearchSpace encodes how to move in each dimension, SA works on
any combination of float and integer variables with no extra code.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from petrou.exceptions import OptimizationError
from petrou.optimization.search_space import SearchSpace

__all__ = ["simulated_annealing"]


def simulated_annealing(
    objective_fn: Callable[[np.ndarray], float],
    search_space: SearchSpace,
    *,
    T_init: float | str = 100.0,
    T_min: float = 1e-3,
    alpha: float = 0.9,
    markov_length: int = 20,
    boltzmann_k: float = 1.0,
    max_iter: int = 1_000,
    maximize: bool = True,
    perturbation: str = "independent",
    random_state: int | None = None,
    return_history: bool = False,
    chi0: float = 0.8,
    auto_samples: int = 50,
) -> tuple[np.ndarray, float] | tuple[np.ndarray, float, list[dict]]:
    """
    Simulated Annealing optimizer.

    Parameters
    ----------
    objective_fn : Callable[[np.ndarray], float]
        Function to optimize. Receives the raw ``float64`` state vector.
        Use ``search_space.decode(state)`` inside if you need typed values.
    search_space : SearchSpace
        Defines bounds, types, and step sizes for every variable.
    T_init : float or "auto"
        Initial temperature. Higher → more exploration early on. The default
        (100) comes from Zhang et al. (2015), who annealed Otsu's criterion,
        whose scores are in the hundreds-to-thousands; for objectives on
        another scale (entropies are ~1–10) a fixed 100 accepts almost every
        worsening move and SA degenerates into a random walk.

        ``"auto"`` computes ``T_init`` so that worsening moves are initially
        accepted with probability ``chi0`` (Ben-Ameur, "Computing the Initial
        Temperature of Simulated Annealing", Comput. Optim. Appl. 29, 2004:
        Eqs. 5–7, ``p = 1``). It samples ``auto_samples`` random
        state/neighbour pairs — ``2 * auto_samples`` extra objective calls not
        counted in ``max_iter``.
    chi0 : float in (0, 1)
        Target initial acceptance ratio of worsening moves for
        ``T_init="auto"``. Default 0.8 (Ben-Ameur's reference value).
    auto_samples : int
        Number of sampled transitions for ``T_init="auto"``.
    T_min : float
        Stopping temperature.
    alpha : float in (0, 1)
        Geometric cooling factor. After each Markov chain: ``T ← T * alpha``.
    markov_length : int
        Number of candidate evaluations per temperature level.
    boltzmann_k : float
        Boltzmann constant analogue in the acceptance formula. Leave at 1.0
        for a dimensionless formulation.
    max_iter : int
        Hard cap on total objective evaluations.
    maximize : bool
        ``True`` to maximise ``objective_fn``, ``False`` to minimise.
    perturbation : {"independent", "single"}
        Neighbourhood strategy forwarded to ``SearchSpace.neighbour``.
    random_state : int or None
        Seed for reproducibility.
    return_history : bool
        When ``True``, also return a convergence trace as a list of dicts
        ``[{"iter": int, "T": float, "best": float}, …]``.

    Returns
    -------
    best_state : np.ndarray, shape (ndim,)
        Raw float64 vector of the best state found.
        Decode with ``search_space.decode(best_state)``.
    best_score : float
    history : list[dict]
        Only returned when ``return_history=True``.

    Raises
    ------
    OptimizationError
        If ``objective_fn`` raises on the initial state evaluation.

    Notes
    -----
    Total chains ≈ log(T_min / T_init) / log(alpha).
    Total evaluations ≈ chains × markov_length, capped at max_iter.

    Examples
    --------
    >>> from petrou.optimization import SearchSpace, simulated_annealing
    >>> space = SearchSpace([
    ...     {"name": "x", "type": "float", "bounds": (-5.0, 5.0), "step": 0.2},
    ... ])
    >>> best, score = simulated_annealing(
    ...     lambda s: -(s[0] ** 2),
    ...     space,
    ...     T_init=50.0, max_iter=500, maximize=True, random_state=0,
    ... )
    >>> space.decode(best)
    {"x": 0.01}
    """
    if max_iter < 1 or markov_length < 1:
        raise ValueError("max_iter and markov_length must be ≥ 1.")
    if not 0.0 < alpha < 1.0:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}.")
    if T_min <= 0:
        raise ValueError(f"T_min must be > 0, got {T_min}.")

    rng = np.random.default_rng(random_state)
    if isinstance(T_init, str):
        if T_init != "auto":
            raise ValueError(f"T_init must be a number or 'auto', got {T_init!r}.")
        T_init = _initial_temperature(objective_fn, search_space, rng, maximize=maximize, chi0=chi0,
                                      n_samples=auto_samples, perturbation=perturbation, k=boltzmann_k)
    elif T_init <= 0:
        raise ValueError(f"T_init must be > 0, got {T_init}.")
    state = search_space.initial_state(rng)

    try:
        f_cur = objective_fn(state)
    except Exception as exc:
        raise OptimizationError(
            f"objective_fn raised on the initial state: {exc}"
        ) from exc

    best_state = state.copy()
    best_score = f_cur
    T = T_init
    iters = 0
    history: list[dict] = []

    while T > T_min and iters < max_iter:
        for _ in range(markov_length):
            s_new = search_space.neighbour(state, rng, perturbation=perturbation)
            f_new = objective_fn(s_new)
            delta = (f_new - f_cur) if maximize else (f_cur - f_new)

            if delta >= 0 or rng.random() < np.exp(delta / (boltzmann_k * T)):
                state, f_cur = s_new, f_new
                if (maximize and f_cur > best_score) or (not maximize and f_cur < best_score):
                    best_state = state.copy()
                    best_score = f_cur

            iters += 1
            if iters >= max_iter:
                break

        if return_history:
            history.append({"iter": iters, "T": T, "best": best_score})
        T *= alpha

    if return_history:
        return best_state, best_score, history
    return best_state, best_score


def _logsumexp(x: np.ndarray) -> float:
    m = float(np.max(x))
    return m + float(np.log(np.sum(np.exp(x - m))))


def _initial_temperature(
    objective_fn: Callable[[np.ndarray], float],
    search_space: SearchSpace,
    rng: np.random.Generator,
    *,
    maximize: bool,
    chi0: float,
    n_samples: int,
    perturbation: str,
    k: float,
    tol: float = 1e-3,
    max_steps: int = 100,
) -> float:
    """
    Ben-Ameur (2004) initial temperature: solve ``chi_hat(T) = chi0`` by the fixed-point
    iteration ``T_{n+1} = T_n * ln(chi_hat(T_n)) / ln(chi0)`` (Eq. 6, p = 1), where

        chi_hat(T) = sum exp(-E_max/T) / sum exp(-E_min/T)          (Eq. 5)

    over sampled *worsening* transitions (E = cost, i.e. -f when maximising), started from
    ``T_1 = -mean(delta) / ln(chi0)`` (Eq. 7). Falls back to 1.0 on a flat sample.
    """
    if not 0.0 < chi0 < 1.0:
        raise ValueError(f"chi0 must be in (0, 1), got {chi0}.")
    sign = -1.0 if maximize else 1.0
    e_lo, e_hi = [], []
    for _ in range(max(1, int(n_samples))):
        s = search_space.initial_state(rng)
        e1 = sign * float(objective_fn(s))
        e2 = sign * float(objective_fn(search_space.neighbour(s, rng, perturbation=perturbation)))
        if np.isfinite(e1) and np.isfinite(e2) and e1 != e2:
            e_lo.append(min(e1, e2))
            e_hi.append(max(e1, e2))
    if not e_lo:
        return 1.0
    e_min, e_max = np.array(e_lo) / k, np.array(e_hi) / k
    T = float(-np.mean(e_max - e_min) / np.log(chi0))
    for _ in range(max_steps):
        log_chi = _logsumexp(-e_max / T) - _logsumexp(-e_min / T)
        if abs(np.exp(log_chi) - chi0) <= tol:
            break
        T *= log_chi / np.log(chi0)
    return T
