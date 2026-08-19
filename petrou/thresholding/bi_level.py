"""
petrou.thresholding.bi_level
=============================
Bi-level (binary) thresholding: Otsu, Shannon, Tsallis, MASI, Renyi,
Kaniadakis, Normalized Graph Cut, Masi–Shannon and Tsallis–Shannon
Long-Range Correlation.

Every public function returns a :class:`ThresholdResult` and follows the
same three-phase pipeline:

1. **Histogram** — computed once from ``img_region`` and reused.
2. **Parameter resolution** — scalar parameters (``q``, ``r``) are either
   fixed by the caller, estimated analytically, or co-optimized jointly
   with ``t``.
3. **Search** — dispatched to the chosen optimizer via :func:`_run_optimizer`.

Optimizer dispatch
------------------
``"exhaustive"``
    Deterministic scan.  Best for Otsu (vectorised O(256)).  Available for
    Tsallis / MASI only when the scalar parameter is already resolved
    (strategy ``"automatic"`` or ``"fixed"``).

``"sa"``
    :func:`~petrou.optimization.sa.simulated_annealing`.  Works for 1-D
    (``t`` only) and 2-D (parameter + ``t``) spaces without restrictions.

``"pso"``
    :class:`~petrou.optimization.pso.PSO`.  Same SearchSpace interface as SA.

``"psolf"``
    :class:`~petrou.optimization.psolf.PSOLF`.  PSO with a Levy-flight
    velocity update (Jensi & Jiji, 2016).  Same SearchSpace interface.

``"hho"``
    :func:`~petrou.optimization.hho.harris_hawks_optimization`.  Harris
    Hawks Optimization (Heidari et al., 2019).  Same SearchSpace interface.

``"de"``
    :func:`~petrou.optimization.de.differential_evolution`.  Differential
    Evolution, DE/rand/1/bin (Storn & Price, 1997).  Same SearchSpace interface.

Adding a new optimizer
-----------------------
Add a branch to :func:`_run_optimizer`.  Nothing else needs to change — all
threshold finders and the multi-level engine call that single dispatcher.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any

import numpy as np

from petrou.exceptions import EmptyHistogramError, IncompatibleStrategyError, InvalidImageShapeError
from petrou.objectives.entropy import (
    kaniadakis_entropy,
    long_range_correlation_shannon_masi,
    long_range_correlation_shannon_tsallis,
    masi_entropy,
    masi_r_adaptive,
    renyi_entropy,
    shannon_entropy,
    tsallis_entropy,
    tsallis_q_automatic,
)
from petrou.objectives.graph_cut import ncut_criterion, ncut_edges, ncut_weight_matrix
from petrou.objectives.variance import otsu_criterion
from petrou.optimization.de import differential_evolution
from petrou.optimization.exhaustive import exhaustive_search
from petrou.optimization.hho import harris_hawks_optimization
from petrou.optimization.pso import PSO
from petrou.optimization.psolf import PSOLF
from petrou.optimization.sa import simulated_annealing
from petrou.optimization.search_space import SearchSpace

__all__ = [
    "ThresholdResult",
    "find_otsu_threshold",
    "find_shannon_threshold",
    "find_tsallis_threshold",
    "find_masi_threshold",
    "find_renyi_threshold",
    "find_kaniadakis_threshold",
    "find_ncut_threshold",
    "find_long_range_shannon_masi_threshold",
    "find_long_range_shannon_tsallis_threshold",
]


# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class ThresholdResult:
    """
    Structured output of every bi-level threshold finder.

    Attributes
    ----------
    threshold : int
        Optimal threshold in ``[0, 255]``.  Apply with ``img > threshold``.
    score : float
        Objective value at the optimum.  Higher = better for all criteria.
    params : dict[str, float | int]
        Criterion-specific estimated or optimized parameters.

        - Otsu → ``{}``
        - Shannon → ``{}``
        - Tsallis → ``{"q": <value>}``
        - MASI → ``{"r": <value>}``
        - Renyi → ``{"alpha": <value>}``
        - Kaniadakis → ``{"kappa": <value>}``
        - Normalized Graph Cut → ``{}``
        - Masi-Shannon Long-Range Correlation → ``{"r": <value>}``
        - Tsallis-Shannon Long-Range Correlation → ``{"q": <value>}``
    optimizer : str
        Which optimizer produced this result.

    Examples
    --------
    >>> result = find_otsu_threshold(img)
    >>> binary = img > result.threshold
    >>> print(result.score, result.optimizer)
    """

    threshold: int
    score: float
    params: dict[str, float | int] = field(default_factory=dict)
    optimizer: str = ""


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _histogram(img: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(img, bins=256, range=(0, 256))
    if hist.sum() == 0:
        raise EmptyHistogramError("Image region is empty — histogram sums to zero.")
    return hist


def _run_optimizer(
    objective_fn: Any,
    space: SearchSpace,
    optimizer: str,
    config: dict,
) -> tuple[np.ndarray, float]:
    """
    Dispatch ``objective_fn`` + ``space`` to the chosen optimizer.

    To add a new optimizer, add a branch here.  Every threshold finder and
    the multi-level engine reach this function, so one change wires everything.

    Parameters
    ----------
    objective_fn : Callable[[np.ndarray], float]
    space : SearchSpace
    optimizer : str
    config : dict
        Keyword arguments forwarded to the optimizer (consumed in-place).

    Returns
    -------
    (best_state: np.ndarray, best_score: float)
    """
    if optimizer == "sa":
        cfg = {"maximize": True, **config}
        result = simulated_annealing(objective_fn, space, **cfg)
        return result[0], result[1]

    if optimizer == "pso":
        n = config.pop("n_particles", 20)
        iters = config.pop("max_iterations", 100)
        mode = config.pop("mode", "max")
        pso = PSO(objective_fn, n, search_space=space, mode=mode, **config)
        return pso.optimize(iters)

    if optimizer == "psolf":
        n = config.pop("n_particles", 25)
        iters = config.pop("max_iterations", 100)
        mode = config.pop("mode", "max")
        psolf = PSOLF(objective_fn, n, search_space=space, mode=mode, **config)
        return psolf.optimize(iters)

    if optimizer == "hho":
        cfg = {"maximize": True, "population_size": 20, "max_iter": 100, **config}
        result = harris_hawks_optimization(objective_fn, space, **cfg)
        return result[0], result[1]

    if optimizer == "de":
        cfg = {"maximize": True, "population_size": 20, "max_iter": 100, **config}
        result = differential_evolution(objective_fn, space, **cfg)
        return result[0], result[1]

    raise IncompatibleStrategyError(
        f"Unknown optimizer '{optimizer}'. Choose 'exhaustive', 'sa', 'pso', 'psolf', 'hho', or 'de'."
    )


def _1d_space(search_range: tuple[int, int], step: int) -> SearchSpace:
    """Convenience: build a single-integer-variable SearchSpace for ``t``."""
    return SearchSpace([{"name": "t", "type": "int", "bounds": search_range, "step": step}])


# ---------------------------------------------------------------------------
# Otsu
# ---------------------------------------------------------------------------

def find_otsu_threshold(
    img_region: np.ndarray,
    *,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (0, 255),
    optimizer_config: dict[str, Any] | None = None,
) -> ThresholdResult:
    """
    Find the Otsu bi-level threshold.

    Parameters
    ----------
    img_region : np.ndarray
        Grayscale pixel array, any shape.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
        ``"exhaustive"`` is strongly recommended — it calls
        ``otsu_criterion(hist)`` (no ``t``), computing all 256 variances in
        one vectorised pass with no loop.
    search_range : (int, int)
        ``[lo, hi)`` inclusive-exclusive threshold interval.
    optimizer_config : dict, optional
        Keyword arguments forwarded to the chosen optimizer.
        SA extra key: ``step`` (int threshold step, default 10).
        PSO / PSOLF extra keys: ``n_particles`` (default 20 / 25),
        ``max_iterations`` (default 100).
        HHO / DE extra keys: ``population_size`` (default 20), ``max_iter`` (default 100).

    Returns
    -------
    ThresholdResult
        ``.params`` is always ``{}``.
    """
    config = dict(optimizer_config or {})
    hist = _histogram(img_region)

    if optimizer == "exhaustive":
        variances = otsu_criterion(hist)          # shape (256,) vectorised
        lo, hi = search_range
        region = variances[lo:hi]
        if region.size == 0:
            return ThresholdResult(threshold=lo, score=-np.inf, optimizer=optimizer)
        idx = int(np.argmax(region))
        return ThresholdResult(threshold=lo + idx, score=float(region[idx]),
                               optimizer=optimizer)

    step = config.pop("step", 10)
    space = _1d_space(search_range, step)
    obj = lambda s: otsu_criterion(hist, int(round(s[0])))
    best, score = _run_optimizer(obj, space, optimizer, config)
    return ThresholdResult(threshold=int(space.decode(best)["t"]),
                           score=score, optimizer=optimizer)


# ---------------------------------------------------------------------------
# Shannon
# ---------------------------------------------------------------------------

def find_shannon_threshold(
    img_region: np.ndarray,
    *,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    add_log_noise: bool = True,
    optimizer_config: dict[str, Any] | None = None,
) -> ThresholdResult:
    """
    Find the Shannon bi-level threshold (Kapur, Sahoo & Wong's maximum entropy sum method).

    Parameters
    ----------
    img_region : np.ndarray
        Grayscale pixel array, any shape.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
        Unlike Otsu, Shannon entropy has no vectorised closed form, so
        ``"exhaustive"`` here is a plain O(256) scan via
        :func:`~petrou.optimization.exhaustive.exhaustive_search`.
    search_range : (int, int)
        ``[lo, hi)`` inclusive-exclusive threshold interval.
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0).
    optimizer_config : dict, optional
        Keyword arguments forwarded to the chosen optimizer.
        Extra SA / PSO / PSOLF / HHO / DE key: ``t_step`` (default 5).

    Returns
    -------
    ThresholdResult
        ``.params`` is always ``{}``.
    """
    config = dict(optimizer_config or {})
    hist = _histogram(img_region)
    obj_1d = partial(shannon_entropy, hist, add_log_noise=add_log_noise)

    if optimizer == "exhaustive":
        t, score = exhaustive_search(obj_1d, search_range)
        return ThresholdResult(threshold=t, score=score, optimizer=optimizer)

    t_step = config.pop("t_step", 5)
    space = _1d_space(search_range, t_step)
    obj = lambda s: obj_1d(int(round(s[0])))
    best, score = _run_optimizer(obj, space, optimizer, config)
    return ThresholdResult(threshold=int(space.decode(best)["t"]),
                           score=score, optimizer=optimizer)


# ---------------------------------------------------------------------------
# Tsallis
# ---------------------------------------------------------------------------

def find_tsallis_threshold(
    img_region: np.ndarray,
    *,
    q_strategy: str = "automatic",
    q_fixed: float | None = None,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    q_bounds: tuple[float, float] = (0.01, 3.0),
    q_step: float = 0.05,
    add_log_noise: bool = False,
    optimizer_config: dict[str, Any] | None = None,
) -> ThresholdResult:
    """
    Find the Tsallis bi-level threshold.

    Parameters
    ----------
    img_region : np.ndarray
    q_strategy : {"automatic", "fixed", "optimize"}
        ``"automatic"``
            Estimate ``q`` analytically via :func:`tsallis_q_automatic`.
            Fast and parameter-free.  Compatible with all optimizers.
        ``"fixed"``
            Use ``q_fixed`` directly.  Compatible with all optimizers.
        ``"optimize"``
            Treat ``q`` as a free variable and co-optimize with ``t``.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}`` — exhaustive search
            cannot enumerate a continuous variable.
    q_fixed : float, optional
        Required when ``q_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
    search_range : (int, int)
        Threshold search bounds ``[lo, hi)``.
    q_bounds : (float, float)
        Bounds for ``q`` when ``q_strategy="optimize"``.
    q_step : float
        Gaussian σ for ``q`` perturbation in SA / PSO / PSOLF.
    add_log_noise : bool
        Add ε = 1e-12 inside log.  Recommended with ``q_strategy="optimize"``.
    optimizer_config : dict, optional
        Extra SA key: ``t_step`` (default 5).
        Extra PSO / PSOLF keys: ``n_particles``, ``max_iterations``.
        Extra HHO / DE keys: ``population_size``, ``max_iter``.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"q": <value>}``.
    """
    config = dict(optimizer_config or {})
    hist = _histogram(img_region)

    if q_strategy == "optimize":
        if optimizer == "exhaustive":
            raise IncompatibleStrategyError(
                "q_strategy='optimize' needs optimizer='sa', 'pso', 'psolf', 'hho', or 'de'. "
                "The joint (q, t) space cannot be exhaustively enumerated. "
                "Use q_strategy='automatic' or 'fixed' with exhaustive."
            )
        t_step = config.pop("t_step", 5)
        space = SearchSpace([
            {"name": "q", "type": "float", "bounds": q_bounds, "step": q_step},
            {"name": "t", "type": "int",   "bounds": search_range, "step": t_step},
        ])
        obj = lambda s: tsallis_entropy(hist, float(s[0]), int(round(s[1])), add_log_noise)
        best, score = _run_optimizer(obj, space, optimizer, config)
        dec = space.decode(best)
        return ThresholdResult(threshold=int(dec["t"]), score=score,
                               params={"q": float(dec["q"])}, optimizer=optimizer)

    if q_strategy == "automatic":
        q, _ = tsallis_q_automatic(hist)
    elif q_strategy == "fixed":
        if q_fixed is None:
            raise IncompatibleStrategyError("q_strategy='fixed' requires q_fixed.")
        q = float(q_fixed)
    else:
        raise IncompatibleStrategyError(
            f"Unknown q_strategy '{q_strategy}'. Choose 'automatic', 'fixed', or 'optimize'."
        )

    obj_1d = partial(tsallis_entropy, hist, q, add_log_noise=add_log_noise)

    if optimizer == "exhaustive":
        t, score = exhaustive_search(obj_1d, search_range)
        return ThresholdResult(threshold=t, score=score, params={"q": q}, optimizer=optimizer)

    t_step = config.pop("t_step", 5)
    space = _1d_space(search_range, t_step)
    obj = lambda s: obj_1d(int(round(s[0])))
    best, score = _run_optimizer(obj, space, optimizer, config)
    return ThresholdResult(threshold=int(space.decode(best)["t"]), score=score,
                           params={"q": q}, optimizer=optimizer)


# ---------------------------------------------------------------------------
# MASI
# ---------------------------------------------------------------------------

def find_masi_threshold(
    img_region: np.ndarray,
    *,
    r_strategy: str = "adaptive",
    r_fixed: float | None = None,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    r_bounds: tuple[float, float] = (0.01, 3.0),
    r_step: float = 0.05,
    add_log_noise: bool = True,
    optimizer_config: dict[str, Any] | None = None,
) -> ThresholdResult:
    """
    Find the MASI bi-level threshold.

    Parameters
    ----------
    img_region : np.ndarray
    r_strategy : {"adaptive", "fixed", "optimize"}
        ``"adaptive"``
            Estimate ``r`` from ``argmax(hist) / max(pixel_value)``.
            Fast.  Compatible with all optimizers.
        ``"fixed"``
            Use ``r_fixed`` directly.  Compatible with all optimizers.
        ``"optimize"``
            Co-optimize ``r`` and ``t`` jointly.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``.
    r_fixed : float, optional
        Required when ``r_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
    search_range : (int, int)
    r_bounds : (float, float)
    r_step : float
    add_log_noise : bool
    optimizer_config : dict, optional

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"r": <value>}``.
    """
    config = dict(optimizer_config or {})
    hist = _histogram(img_region)

    if r_strategy == "optimize":
        if optimizer == "exhaustive":
            raise IncompatibleStrategyError(
                "r_strategy='optimize' needs optimizer='sa', 'pso', 'psolf', 'hho', or 'de'. "
                "The joint (r, t) space cannot be exhaustively enumerated."
            )
        t_step = config.pop("t_step", 5)
        space = SearchSpace([
            {"name": "r", "type": "float", "bounds": r_bounds, "step": r_step},
            {"name": "t", "type": "int",   "bounds": search_range, "step": t_step},
        ])
        obj = lambda s: masi_entropy(hist, float(s[0]), int(round(s[1])), add_log_noise)
        best, score = _run_optimizer(obj, space, optimizer, config)
        dec = space.decode(best)
        return ThresholdResult(threshold=int(dec["t"]), score=score,
                               params={"r": float(dec["r"])}, optimizer=optimizer)

    if r_strategy == "adaptive":
        r = masi_r_adaptive(hist, img_region)
    elif r_strategy == "fixed":
        if r_fixed is None:
            raise IncompatibleStrategyError("r_strategy='fixed' requires r_fixed.")
        r = float(r_fixed)
    else:
        raise IncompatibleStrategyError(
            f"Unknown r_strategy '{r_strategy}'. Choose 'adaptive', 'fixed', or 'optimize'."
        )

    obj_1d = partial(masi_entropy, hist, r, add_log_noise=add_log_noise)

    if optimizer == "exhaustive":
        t, score = exhaustive_search(obj_1d, search_range)
        return ThresholdResult(threshold=t, score=score, params={"r": r}, optimizer=optimizer)

    t_step = config.pop("t_step", 5)
    space = _1d_space(search_range, t_step)
    obj = lambda s: obj_1d(int(round(s[0])))
    best, score = _run_optimizer(obj, space, optimizer, config)
    return ThresholdResult(threshold=int(space.decode(best)["t"]), score=score,
                           params={"r": r}, optimizer=optimizer)


# ---------------------------------------------------------------------------
# Renyi
# ---------------------------------------------------------------------------

def find_renyi_threshold(
    img_region: np.ndarray,
    *,
    alpha_strategy: str = "fixed",
    alpha_fixed: float = 0.7,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    alpha_bounds: tuple[float, float] = (0.01, 3.0),
    alpha_step: float = 0.05,
    add_log_noise: bool = True,
    optimizer_config: dict[str, Any] | None = None,
) -> ThresholdResult:
    """
    Find the Renyi bi-level threshold (Sahoo, Wilkins & Yeager, 1997).

    Unlike Tsallis / MASI, the source paper proposes no image-derived
    heuristic for ``alpha`` — only a fixed literature value (``0.7``, also
    cited as typical for Tsallis) and a three-regime combination formula
    outside this criterion's scope. Accordingly there is no ``"automatic"``
    strategy here, only ``"fixed"`` and ``"optimize"``.

    Parameters
    ----------
    img_region : np.ndarray
    alpha_strategy : {"fixed", "optimize"}
        ``"fixed"``
            Use ``alpha_fixed`` directly.
        ``"optimize"``
            Treat ``alpha`` as a free variable and co-optimize with ``t``.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}`` —
            exhaustive search cannot enumerate a continuous variable.
    alpha_fixed : float
        Renyi entropic order, used when ``alpha_strategy="fixed"``. Must not
        equal ``1`` — values very close to 1 fall back to the Shannon limit
        automatically. Default ``0.7`` per Sahoo et al.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
    search_range : (int, int)
        Threshold search bounds ``[lo, hi)``.
    alpha_bounds : (float, float)
        Bounds for ``alpha`` when ``alpha_strategy="optimize"``.
    alpha_step : float
        Gaussian σ for ``alpha`` perturbation in SA / PSO / PSOLF.
    add_log_noise : bool
        Add ε = 1e-12 inside log. Default ``True`` — Renyi logs at every
        ``alpha``, not just the Shannon limit.
    optimizer_config : dict, optional
        Extra SA key: ``t_step`` (default 5).
        Extra PSO / PSOLF keys: ``n_particles``, ``max_iterations``.
        Extra HHO / DE keys: ``population_size``, ``max_iter``.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"alpha": <value>}``.
    """
    config = dict(optimizer_config or {})
    hist = _histogram(img_region)

    if alpha_strategy == "optimize":
        if optimizer == "exhaustive":
            raise IncompatibleStrategyError(
                "alpha_strategy='optimize' needs optimizer='sa', 'pso', 'psolf', 'hho', or 'de'. "
                "The joint (alpha, t) space cannot be exhaustively enumerated."
            )
        t_step = config.pop("t_step", 5)
        space = SearchSpace([
            {"name": "alpha", "type": "float", "bounds": alpha_bounds, "step": alpha_step},
            {"name": "t",     "type": "int",   "bounds": search_range, "step": t_step},
        ])
        obj = lambda s: renyi_entropy(hist, float(s[0]), int(round(s[1])), add_log_noise)
        best, score = _run_optimizer(obj, space, optimizer, config)
        dec = space.decode(best)
        return ThresholdResult(threshold=int(dec["t"]), score=score,
                               params={"alpha": float(dec["alpha"])}, optimizer=optimizer)

    if alpha_strategy != "fixed":
        raise IncompatibleStrategyError(
            f"Unknown alpha_strategy '{alpha_strategy}'. Choose 'fixed' or 'optimize'."
        )

    alpha = float(alpha_fixed)
    obj_1d = partial(renyi_entropy, hist, alpha, add_log_noise=add_log_noise)

    if optimizer == "exhaustive":
        t, score = exhaustive_search(obj_1d, search_range)
        return ThresholdResult(threshold=t, score=score, params={"alpha": alpha}, optimizer=optimizer)

    t_step = config.pop("t_step", 5)
    space = _1d_space(search_range, t_step)
    obj = lambda s: obj_1d(int(round(s[0])))
    best, score = _run_optimizer(obj, space, optimizer, config)
    return ThresholdResult(threshold=int(space.decode(best)["t"]), score=score,
                           params={"alpha": alpha}, optimizer=optimizer)


# ---------------------------------------------------------------------------
# Kaniadakis
# ---------------------------------------------------------------------------

def find_kaniadakis_threshold(
    img_region: np.ndarray,
    *,
    kappa_strategy: str = "fixed",
    kappa_fixed: float = 0.8,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    kappa_bounds: tuple[float, float] = (0.01, 0.99),
    kappa_step: float = 0.05,
    optimizer_config: dict[str, Any] | None = None,
) -> ThresholdResult:
    """
    Find the Kaniadakis bi-level threshold (Lei & Fan, 2019).

    Lei & Fan's own contribution is optimizing ``kappa`` against a
    clustering validity index (Xie-Beni) rather than the entropy criterion
    itself — outside this function's scope. ``"optimize"`` here instead
    co-optimizes ``kappa`` jointly with ``t`` against the entropy criterion,
    keeping the same pattern used by Tsallis / MASI / Renyi.

    Parameters
    ----------
    img_region : np.ndarray
    kappa_strategy : {"fixed", "optimize"}
        ``"fixed"``
            Use ``kappa_fixed`` directly.
        ``"optimize"``
            Treat ``kappa`` as a free variable and co-optimize with ``t``.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``.
    kappa_fixed : float
        Kaniadakis index, ``0 < kappa < 1``, used when ``kappa_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
    search_range : (int, int)
    kappa_bounds : (float, float)
        Bounds for ``kappa`` when ``kappa_strategy="optimize"``, kept inside
        ``(0, 1)`` per the definition of Kaniadakis entropy.
    kappa_step : float
    optimizer_config : dict, optional
        Extra SA key: ``t_step`` (default 5).
        Extra PSO / PSOLF keys: ``n_particles``, ``max_iterations``.
        Extra HHO / DE keys: ``population_size``, ``max_iter``.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"kappa": <value>}``.
    """
    config = dict(optimizer_config or {})
    hist = _histogram(img_region)

    if kappa_strategy == "optimize":
        if optimizer == "exhaustive":
            raise IncompatibleStrategyError(
                "kappa_strategy='optimize' needs optimizer='sa', 'pso', 'psolf', 'hho', or 'de'. "
                "The joint (kappa, t) space cannot be exhaustively enumerated."
            )
        t_step = config.pop("t_step", 5)
        space = SearchSpace([
            {"name": "kappa", "type": "float", "bounds": kappa_bounds, "step": kappa_step},
            {"name": "t",     "type": "int",   "bounds": search_range, "step": t_step},
        ])
        obj = lambda s: kaniadakis_entropy(hist, float(s[0]), int(round(s[1])))
        best, score = _run_optimizer(obj, space, optimizer, config)
        dec = space.decode(best)
        return ThresholdResult(threshold=int(dec["t"]), score=score,
                               params={"kappa": float(dec["kappa"])}, optimizer=optimizer)

    if kappa_strategy != "fixed":
        raise IncompatibleStrategyError(
            f"Unknown kappa_strategy '{kappa_strategy}'. Choose 'fixed' or 'optimize'."
        )

    kappa = float(kappa_fixed)
    obj_1d = partial(kaniadakis_entropy, hist, kappa)

    if optimizer == "exhaustive":
        t, score = exhaustive_search(obj_1d, search_range)
        return ThresholdResult(threshold=t, score=score, params={"kappa": kappa}, optimizer=optimizer)

    t_step = config.pop("t_step", 5)
    space = _1d_space(search_range, t_step)
    obj = lambda s: obj_1d(int(round(s[0])))
    best, score = _run_optimizer(obj, space, optimizer, config)
    return ThresholdResult(threshold=int(space.decode(best)["t"]), score=score,
                           params={"kappa": kappa}, optimizer=optimizer)


# ---------------------------------------------------------------------------
# Normalized Graph Cut
# ---------------------------------------------------------------------------

def find_ncut_threshold(
    img_region: np.ndarray,
    *,
    d_i: float = 625.0,
    d_x: float = 4.0,
    r: int = 2,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    optimizer_config: dict[str, Any] | None = None,
) -> ThresholdResult:
    """
    Find the bi-level threshold minimising the normalized graph cut
    (Tao, Jin & Liu, 2007).

    Builds the 256x256 gray-level cut matrix M from the image's local
    pixel neighbourhood (radius ``r``), then finds the threshold splitting
    gray levels into A={0..t}, B={t+1..255} that minimises

        Ncut(A,B) = cut(A,B)/(asso(A,A)+cut(A,B)) + cut(A,B)/(asso(B,B)+cut(A,B))

    See :mod:`petrou.objectives.graph_cut` for how M is built and scored.

    Unlike every other bi-level criterion here, this one needs the image's
    spatial layout, not just its histogram — ``img_region`` must be 2-D.

    ``d_i``, ``d_x`` and ``r`` control how the pixel graph is built (edge
    weight bandwidth and neighbourhood radius), not the Ncut criterion
    itself — the paper always fixes them as application constants rather
    than tuning them per image, so there is no ``"optimize"`` strategy
    here: co-optimizing ``d_i`` against Ncut would reward shrinking it
    towards zero (which mutes every cross-cluster edge and drives Ncut to
    ~0 for almost any threshold sitting in a sparse histogram region),
    not a genuinely better split.

    Parameters
    ----------
    img_region : np.ndarray, shape (H, W)
        Grayscale pixel array. Must be 2-D (unlike the histogram-only
        criteria above, which accept any shape).
    d_i : float
        Intensity-difference sensitivity, paper's ``d_I``. Default 625,
        the value used throughout the paper's experiments.
    d_x : float
        Spatial-distance sensitivity, paper's ``d_X``. Default 4.
    r : int
        Neighbourhood radius: pixels connect iff their Euclidean distance
        is ``< r``. Default 2 — the paper found this "enough in most
        applications" at a fraction of the cost of larger ``r``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
        ``"exhaustive"`` scores every ``t`` in one vectorised pass over M —
        the same O(256^2) trick as Otsu's O(256) scan, once M is built.
    search_range : (int, int)
        ``[lo, hi)`` inclusive-exclusive threshold interval. ``t=255``
        (empty B) is never a valid split regardless of this range.
    optimizer_config : dict, optional
        Same keys as every other bi-level finder — see module docstring.

    Returns
    -------
    ThresholdResult
        ``.params`` is always ``{}`` — ``d_i``/``d_x``/``r`` are fixed
        construction constants, not estimated or optimized values.
    """
    if img_region.ndim != 2:
        raise InvalidImageShapeError(
            f"find_ncut_threshold needs a 2-D image (got shape {img_region.shape}) "
            "— the graph is built from pixel spatial layout, not just the histogram."
        )

    config = dict(optimizer_config or {})
    gray_i, gray_j, dist_sq = ncut_edges(img_region, r)
    M = ncut_weight_matrix(gray_i, gray_j, dist_sq, d_i=float(d_i), d_x=float(d_x))

    if optimizer == "exhaustive":
        scores = ncut_criterion(M)
        lo, hi = search_range
        region = scores[lo:hi]
        if region.size == 0:
            return ThresholdResult(threshold=lo, score=-np.inf, optimizer=optimizer)
        idx = int(np.argmax(region))
        return ThresholdResult(threshold=lo + idx, score=float(region[idx]), optimizer=optimizer)

    t_step = config.pop("t_step", 5)
    space = _1d_space(search_range, t_step)
    obj = lambda s: ncut_criterion(M, int(round(s[0])))
    best, score = _run_optimizer(obj, space, optimizer, config)
    return ThresholdResult(threshold=int(space.decode(best)["t"]), score=score, optimizer=optimizer)


# ---------------------------------------------------------------------------
# Masi-Shannon Long-Range Correlation
# ---------------------------------------------------------------------------

def find_long_range_shannon_masi_threshold(
    img_region: np.ndarray,
    *,
    masi_side: str = "foreground",
    r_strategy: str = "optimize",
    r_fixed: float | None = None,
    optimizer: str = "sa",
    search_range: tuple[int, int] = (1, 255),
    r_bounds: tuple[float, float] = (0.01, 3.0),
    r_step: float = 0.05,
    add_log_noise: bool = True,
    optimizer_config: dict[str, Any] | None = None,
) -> ThresholdResult:
    """
    Find the bi-level threshold via the Masi-Shannon long-range correlation
    trade-off (Ferreira Júnior, Mello, Ribeiro & Giraldi, "A Masi-Entropy
    Image Thresholding Based on Long-Range Correlation", Entropy, 2025).

    Maximises :func:`~petrou.objectives.entropy.long_range_correlation_shannon_masi`:
    Shannon entropy (short-range correlation) on one side of the split,
    MASI entropy of order ``r`` (long-range correlation) on the other, and
    takes the *minimum* of the two — see that function's docstring for the
    two equations this implements (``masi_side="foreground"``/``"background"``).

    Unlike every other criterion in this module, this one has no sensible
    ``"fixed"``-by-default use: the paper's whole contribution is that a
    good ``r`` is very image-sensitive and worth searching for (unlike
    Tsallis' ``q``, whose optimum the paper reports as comparatively
    insensitive) — no closed-form or adaptive estimate for ``r`` is
    proposed, only a simulated-annealing search. Accordingly
    ``r_strategy`` defaults to ``"optimize"`` and ``optimizer`` defaults to
    ``"sa"`` here, matching the paper directly; every other stochastic
    optimizer in this library (``"pso"``, ``"psolf"``, ``"hho"``) works too.

    This criterion is bi-level only — the source paper explicitly leaves a
    multilevel generalisation as an open problem, so no
    ``multilevel_long_range`` is offered here either.

    Parameters
    ----------
    img_region : np.ndarray
        Grayscale pixel array, any shape.
    masi_side : {"foreground", "background"}
        Which side of the split gets MASI entropy instead of Shannon.
        ``"foreground"`` (default) is the paper's primary proposal (eq. 12).
        Try ``"background"`` (eq. 13) when ``"foreground"`` doesn't reach a
        good threshold — the paper reports this as image-dependent, with
        no rule to pick one ahead of time. Compare the two with
        :func:`~petrou.metrics.uniformity.uniformity_measure` when no
        ground truth is available.
    r_strategy : {"fixed", "optimize"}
        ``"fixed"``
            Use ``r_fixed`` directly. Compatible with all optimizers,
            including ``"exhaustive"``.
        ``"optimize"`` (default)
            Treat ``r`` as a free variable and co-optimize with ``t``.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``.
    r_fixed : float, optional
        Required when ``r_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
        Defaults to ``"sa"`` here (see above), not ``"exhaustive"``.
    search_range : (int, int)
        ``[lo, hi)`` inclusive-exclusive threshold interval.
    r_bounds : (float, float)
        Bounds for ``r`` when ``r_strategy="optimize"``.
    r_step : float
        Gaussian sigma for ``r`` perturbation in SA / PSO / PSOLF.
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0).
    optimizer_config : dict, optional
        Same keys as every other bi-level finder — see module docstring.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"r": <value>}``.
    """
    if masi_side not in ("foreground", "background"):
        raise IncompatibleStrategyError(
            f"Unknown masi_side '{masi_side}'. Choose 'foreground' or 'background'."
        )

    config = dict(optimizer_config or {})
    hist = _histogram(img_region)

    if r_strategy == "optimize":
        if optimizer == "exhaustive":
            raise IncompatibleStrategyError(
                "r_strategy='optimize' needs optimizer='sa', 'pso', 'psolf', 'hho', or 'de'. "
                "The joint (r, t) space cannot be exhaustively enumerated. "
                "Use r_strategy='fixed' with exhaustive."
            )
        t_step = config.pop("t_step", 5)
        space = SearchSpace([
            {"name": "r", "type": "float", "bounds": r_bounds, "step": r_step},
            {"name": "t", "type": "int",   "bounds": search_range, "step": t_step},
        ])
        obj = lambda s: long_range_correlation_shannon_masi(
            hist, float(s[0]), int(round(s[1])), masi_side, add_log_noise
        )
        best, score = _run_optimizer(obj, space, optimizer, config)
        dec = space.decode(best)
        return ThresholdResult(threshold=int(dec["t"]), score=score,
                               params={"r": float(dec["r"])}, optimizer=optimizer)

    if r_strategy != "fixed":
        raise IncompatibleStrategyError(
            f"Unknown r_strategy '{r_strategy}'. Choose 'fixed' or 'optimize'."
        )
    if r_fixed is None:
        raise IncompatibleStrategyError("r_strategy='fixed' requires r_fixed.")

    r = float(r_fixed)
    obj_1d = partial(long_range_correlation_shannon_masi, hist, r, masi_side=masi_side, add_log_noise=add_log_noise)

    if optimizer == "exhaustive":
        t, score = exhaustive_search(obj_1d, search_range)
        return ThresholdResult(threshold=t, score=score, params={"r": r}, optimizer=optimizer)

    t_step = config.pop("t_step", 5)
    space = _1d_space(search_range, t_step)
    obj = lambda s: obj_1d(int(round(s[0])))
    best, score = _run_optimizer(obj, space, optimizer, config)
    return ThresholdResult(threshold=int(space.decode(best)["t"]), score=score,
                           params={"r": r}, optimizer=optimizer)


# ---------------------------------------------------------------------------
# Tsallis-Shannon Long-Range Correlation
# ---------------------------------------------------------------------------

def find_long_range_shannon_tsallis_threshold(
    img_region: np.ndarray,
    *,
    tsallis_side: str = "foreground",
    q_strategy: str = "optimize",
    q_fixed: float | None = None,
    optimizer: str = "sa",
    search_range: tuple[int, int] = (1, 255),
    q_bounds: tuple[float, float] = (0.01, 3.0),
    q_step: float = 0.05,
    add_log_noise: bool = False,
    optimizer_config: dict[str, Any] | None = None,
) -> ThresholdResult:
    """
    Find the bi-level threshold via the Tsallis-Shannon long-range
    correlation trade-off (Lin & Ou).

    Maximises :func:`~petrou.objectives.entropy.long_range_correlation_shannon_tsallis`:
    Shannon entropy (short-range correlation) on one side of the split,
    Tsallis entropy of order ``q`` (long-range correlation) on the other,
    and takes the *minimum* of the two — see that function's docstring for
    the two equations this implements
    (``tsallis_side="foreground"``/``"background"``). Same family as
    :func:`find_long_range_shannon_masi_threshold`, with Tsallis standing
    in for MASI as the long-range side.

    Like its MASI sibling, this trade-off has no purpose-built estimate for
    ``q`` — :func:`~petrou.objectives.entropy.tsallis_q_automatic` was
    designed for the plain :func:`~petrou.objectives.entropy.tsallis_entropy`
    criterion (minimising ``S_q / S_q_max``), not this min-of-two-entropies
    trade-off, so it is not reused here for the same reason
    :func:`~petrou.objectives.entropy.masi_r_adaptive` isn't reused by the
    MASI sibling. Accordingly ``q_strategy`` defaults to ``"optimize"`` and
    ``optimizer`` defaults to ``"sa"``, matching the MASI sibling; every
    other stochastic optimizer in this library (``"pso"``, ``"psolf"``,
    ``"hho"``, ``"de"``) works too.

    This criterion is bi-level only, matching its MASI sibling — no
    ``multilevel_long_range`` is offered here either.

    Parameters
    ----------
    img_region : np.ndarray
        Grayscale pixel array, any shape.
    tsallis_side : {"foreground", "background"}
        Which side of the split gets Tsallis entropy instead of Shannon.
        No rule favours one side ahead of time — compare both, e.g. with
        :func:`~petrou.metrics.uniformity.uniformity_measure`.
    q_strategy : {"fixed", "optimize"}
        ``"fixed"``
            Use ``q_fixed`` directly. Compatible with all optimizers,
            including ``"exhaustive"``.
        ``"optimize"`` (default)
            Treat ``q`` as a free variable and co-optimize with ``t``.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``.
    q_fixed : float, optional
        Required when ``q_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
        Defaults to ``"sa"`` here (see above), not ``"exhaustive"``.
    search_range : (int, int)
        ``[lo, hi)`` inclusive-exclusive threshold interval.
    q_bounds : (float, float)
        Bounds for ``q`` when ``q_strategy="optimize"``.
    q_step : float
        Gaussian sigma for ``q`` perturbation in SA / PSO / PSOLF.
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0). Default
        ``False``, matching :func:`~petrou.objectives.entropy.tsallis_entropy`.
    optimizer_config : dict, optional
        Same keys as every other bi-level finder — see module docstring.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"q": <value>}``.
    """
    if tsallis_side not in ("foreground", "background"):
        raise IncompatibleStrategyError(
            f"Unknown tsallis_side '{tsallis_side}'. Choose 'foreground' or 'background'."
        )

    config = dict(optimizer_config or {})
    hist = _histogram(img_region)

    if q_strategy == "optimize":
        if optimizer == "exhaustive":
            raise IncompatibleStrategyError(
                "q_strategy='optimize' needs optimizer='sa', 'pso', 'psolf', 'hho', or 'de'. "
                "The joint (q, t) space cannot be exhaustively enumerated. "
                "Use q_strategy='fixed' with exhaustive."
            )
        t_step = config.pop("t_step", 5)
        space = SearchSpace([
            {"name": "q", "type": "float", "bounds": q_bounds, "step": q_step},
            {"name": "t", "type": "int",   "bounds": search_range, "step": t_step},
        ])
        obj = lambda s: long_range_correlation_shannon_tsallis(
            hist, float(s[0]), int(round(s[1])), tsallis_side, add_log_noise
        )
        best, score = _run_optimizer(obj, space, optimizer, config)
        dec = space.decode(best)
        return ThresholdResult(threshold=int(dec["t"]), score=score,
                               params={"q": float(dec["q"])}, optimizer=optimizer)

    if q_strategy != "fixed":
        raise IncompatibleStrategyError(
            f"Unknown q_strategy '{q_strategy}'. Choose 'fixed' or 'optimize'."
        )
    if q_fixed is None:
        raise IncompatibleStrategyError("q_strategy='fixed' requires q_fixed.")

    q = float(q_fixed)
    obj_1d = partial(long_range_correlation_shannon_tsallis, hist, q, tsallis_side=tsallis_side, add_log_noise=add_log_noise)

    if optimizer == "exhaustive":
        t, score = exhaustive_search(obj_1d, search_range)
        return ThresholdResult(threshold=t, score=score, params={"q": q}, optimizer=optimizer)

    t_step = config.pop("t_step", 5)
    space = _1d_space(search_range, t_step)
    obj = lambda s: obj_1d(int(round(s[0])))
    best, score = _run_optimizer(obj, space, optimizer, config)
    return ThresholdResult(threshold=int(space.decode(best)["t"]), score=score,
                           params={"q": q}, optimizer=optimizer)
