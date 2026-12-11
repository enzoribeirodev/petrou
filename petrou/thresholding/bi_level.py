"""
petrou.thresholding.bi_level
=============================
Bi-level (binary) thresholding: Otsu, Shannon, Tsallis, MASI, Renyi,
Kaniadakis, Normalized Graph Cut, Masi–Shannon and Tsallis–Shannon
Long-Range Correlation.

Every public function returns a :class:`ThresholdResult` and follows the
same three-phase pipeline:

1. **Histogram** — computed once from ``img_region`` and reused.
2. **Parameter resolution** — scalar parameters (``q``, ``r``, ``alpha``,
   ``kappa``) are either fixed by the caller, estimated analytically,
   chosen by segmentation quality (``"quality"``: an optimizer searches the
   index alone, ``t`` is solved exactly for each candidate and the result is
   judged by the uniformity measure or by error against a ground truth), or
   co-optimized jointly with ``t`` (``"optimize"``).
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
Add an entry to ``_OPTIMIZERS``.  Nothing else needs to change — all
threshold finders and the multi-level engine call that single dispatcher.

``search_range`` is half-open ``[lo, hi)`` for every optimizer, and is narrowed to
the region's occupied grey levels (a threshold outside them splits nothing).
"""

from __future__ import annotations

import inspect
import warnings
from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable

import numpy as np

from petrou.exceptions import (
    DegenerateRegionError,
    EmptyHistogramError,
    IncompatibleStrategyError,
    InvalidImageError,
    InvalidImageShapeError,
)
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

def _validate_image(img: np.ndarray) -> np.ndarray:
    """Reject pixel values the 256-bin histogram would silently drop or mis-bin."""
    arr = np.asarray(img)
    if arr.size == 0:
        raise EmptyHistogramError("Image region is empty — histogram sums to zero.")
    if arr.dtype == bool or not (np.issubdtype(arr.dtype, np.integer) or np.issubdtype(arr.dtype, np.floating)):
        raise InvalidImageError(f"Expected a numeric grey-level array, got dtype {arr.dtype}.")
    if np.issubdtype(arr.dtype, np.floating) and not np.all(np.isfinite(arr)):
        raise InvalidImageError("Image contains NaN or infinite values.")
    lo, hi = float(arr.min()), float(arr.max())
    if lo < 0 or hi > 255:
        raise InvalidImageError(
            f"Grey levels must lie in [0, 255] (8-bit range); got [{lo:g}, {hi:g}]. "
            "Rescale the image first, e.g. to uint8."
        )
    if np.issubdtype(arr.dtype, np.floating) and hi <= 1.0:
        raise InvalidImageError(
            "Float image appears normalised to [0, 1]; petrou expects grey levels in [0, 255]. "
            "Multiply by 255 (and cast to uint8) first."
        )
    return arr


def _histogram(img: np.ndarray) -> np.ndarray:
    hist, _ = np.histogram(_validate_image(img), bins=256, range=(0, 256))
    return hist


def _effective_range(hist: np.ndarray, search_range: tuple[int, int]) -> tuple[int, int]:
    """
    Intersect the half-open ``search_range`` ``[lo, hi)`` with the thresholds that actually split
    the region: ``t`` in ``[first, last)``, where first/last are the darkest/brightest occupied
    grey levels. Thresholds outside that interval put every pixel on one side, so excluding them
    changes no optimum — but it stops an all-tied score vector (e.g. a two-level image under an
    entropy criterion, where every split scores 0) from resolving to a useless ``t=lo``.
    """
    lo, hi = int(search_range[0]), int(search_range[1])
    occupied = np.flatnonzero(hist)
    first, last = int(occupied[0]), int(occupied[-1])
    lo_eff, hi_eff = max(lo, first), min(hi, last)
    if lo_eff >= hi_eff:
        raise DegenerateRegionError(
            f"No threshold in search_range [{lo}, {hi}) splits this region "
            f"(occupied grey levels: [{first}, {last}])."
        )
    return lo_eff, hi_eff


# --------------------------------------------------------------------------- optimizer registry

def _swarm_runner(cls: type, default_particles: int):
    def run(objective_fn, space: SearchSpace, cfg: dict) -> tuple[np.ndarray, float]:
        n = cfg.pop("n_particles", default_particles)
        iters = cfg.pop("max_iterations", 100)
        mode = cfg.pop("mode", "max")
        return cls(objective_fn, n, search_space=space, mode=mode, **cfg).optimize(iters)

    return run


def _function_runner(fn, **defaults):
    def run(objective_fn, space: SearchSpace, cfg: dict) -> tuple[np.ndarray, float]:
        result = fn(objective_fn, space, **{"maximize": True, **defaults, **cfg})
        return result[0], result[1]

    return run


def _kwonly(fn) -> set[str]:
    return {
        name for name, p in inspect.signature(fn).parameters.items()
        if p.kind in (p.KEYWORD_ONLY, p.POSITIONAL_OR_KEYWORD)
    }


_SWARM_EXTRA = {"n_particles", "max_iterations", "mode"}

# name -> (runner, accepted optimizer_config keys, seed keyword)
_OPTIMIZERS: dict[str, tuple[Any, set[str], str]] = {
    "sa": (_function_runner(simulated_annealing), _kwonly(simulated_annealing), "random_state"),
    "pso": (_swarm_runner(PSO, 20), _kwonly(PSO.__init__) | _SWARM_EXTRA, "seed"),
    "psolf": (_swarm_runner(PSOLF, 25), _kwonly(PSOLF.__init__) | _SWARM_EXTRA, "seed"),
    "hho": (
        _function_runner(harris_hawks_optimization, population_size=20, max_iter=100),
        _kwonly(harris_hawks_optimization), "random_state",
    ),
    "de": (
        _function_runner(differential_evolution, population_size=20, max_iter=100),
        _kwonly(differential_evolution), "random_state",
    ),
}
_RESERVED = {"self", "objective_fn", "search_space", "num_particles", "return_history"}
_STOCHASTIC = ", ".join(repr(k) for k in _OPTIMIZERS)


def _run_optimizer(
    objective_fn: Any,
    space: SearchSpace,
    optimizer: str,
    config: dict,
) -> tuple[np.ndarray, float]:
    """
    Dispatch ``objective_fn`` + ``space`` to the chosen optimizer.

    To add a new optimizer, add an entry to ``_OPTIMIZERS``.  Every threshold finder and
    the multi-level engine reach this function, so one change wires everything.

    ``seed`` and ``random_state`` are accepted interchangeably for every optimizer.
    Any other key the optimizer does not accept raises :class:`IncompatibleStrategyError`.

    Returns
    -------
    (best_state: np.ndarray, best_score: float)
    """
    if optimizer not in _OPTIMIZERS:
        raise IncompatibleStrategyError(
            f"Unknown optimizer '{optimizer}'. Choose 'exhaustive', {_STOCHASTIC}."
        )
    runner, accepted, seed_key = _OPTIMIZERS[optimizer]
    cfg = dict(config)
    other = "random_state" if seed_key == "seed" else "seed"
    if other in cfg:
        if seed_key in cfg:
            raise IncompatibleStrategyError("Pass only one of 'seed' / 'random_state', not both.")
        cfg[seed_key] = cfg.pop(other)
    unknown = set(cfg) - (accepted - _RESERVED)
    if unknown:
        raise IncompatibleStrategyError(
            f"optimizer_config keys {sorted(unknown)} are not accepted by optimizer '{optimizer}'. "
            f"Valid keys: {sorted(accepted - _RESERVED)} (+ 't_step' for the threshold step)."
        )
    return runner(objective_fn, space, cfg)


def _search(
    hist: np.ndarray,
    search_range: tuple[int, int],
    optimizer: str,
    optimizer_config: dict[str, Any] | None,
    *,
    score_t: Callable[[int], float] | None = None,
    all_t: Callable[[], np.ndarray] | None = None,
    joint: tuple[str, tuple[float, float], float, Callable[[float, int], float]] | None = None,
    step_default: int = 5,
) -> tuple[int, float, float | None]:
    """
    Shared search driver behind every bi-level finder.

    ``search_range`` is half-open ``[lo, hi)`` for *every* optimizer (it used to be inclusive for
    the stochastic ones) and is intersected with the region's occupied grey levels
    (:func:`_effective_range`).

    Exactly one of ``score_t`` (1-D problem, ``t`` only) or ``joint`` (``(name, bounds, step,
    score(param, t))`` — co-optimize a scalar parameter with ``t``) is given. ``all_t`` optionally
    returns the vectorised score of every ``t`` for the exhaustive path.

    Returns ``(threshold, score, param_or_None)``.
    """
    if joint is not None and optimizer == "exhaustive":
        name = joint[0]
        raise IncompatibleStrategyError(
            f"{name}_strategy='optimize' needs optimizer in {{{_STOCHASTIC}}}. "
            f"The joint ({name}, t) space cannot be exhaustively enumerated; use a fixed {name} with exhaustive."
        )
    if optimizer != "exhaustive" and optimizer not in _OPTIMIZERS:
        raise IncompatibleStrategyError(f"Unknown optimizer '{optimizer}'. Choose 'exhaustive', {_STOCHASTIC}.")

    config = dict(optimizer_config or {})
    step = config.pop("t_step", step_default)
    lo, hi = _effective_range(hist, search_range)

    def clamp(x: float) -> int:
        return min(max(int(round(float(x))), lo), hi - 1)

    # Integer SearchSpace bounds are inclusive and need lo < hi; with a single candidate,
    # widen by one and let clamp() fold it back.
    t_var = {"name": "t", "type": "int", "bounds": (lo, max(hi - 1, lo + 1)), "step": step}

    if joint is not None:
        name, bounds, pstep, score_pt = joint
        space = SearchSpace([{"name": name, "type": "float", "bounds": bounds, "step": pstep}, t_var])
        best, score = _run_optimizer(lambda s: score_pt(float(s[0]), clamp(s[1])), space, optimizer, config)
        return clamp(best[1]), float(score), float(best[0])

    assert score_t is not None
    if optimizer == "exhaustive":
        if all_t is not None:
            region = all_t()[lo:hi]
            idx = int(np.argmax(region))
            return lo + idx, float(region[idx]), None
        t, score = exhaustive_search(score_t, (lo, hi))
        return int(t), float(score), None

    space = SearchSpace([t_var])
    best, score = _run_optimizer(lambda s: score_t(clamp(s[0])), space, optimizer, config)
    return clamp(best[0]), float(score), None


def _require(value: float | None, strategy: str, name: str) -> float:
    if value is None:
        raise IncompatibleStrategyError(f"{strategy}='fixed' requires {name}.")
    return float(value)


def _check_strategy(value: str, allowed: tuple[str, ...], strategy: str) -> None:
    if value not in allowed:
        choices = ", ".join(repr(a) for a in allowed)
        raise IncompatibleStrategyError(f"Unknown {strategy} '{value}'. Choose {choices}.")


def _check_side(value: str, name: str) -> None:
    if value not in ("foreground", "background"):
        raise IncompatibleStrategyError(f"Unknown {name} '{value}'. Choose 'foreground' or 'background'.")


# --------------------------------------------------------------------------- index by segmentation quality

class _IndexProblem:
    """
    Nested search for an entropic index ``p``: the threshold ``t_opt(p) = argmax_t F(t, p)`` is
    solved exactly (every ``t`` in the effective range, vectorised), and ``p`` is judged by the
    quality of the segmentation ``img > t_opt(p)`` — the uniformity measure, or minus the
    misclassification error when a ground truth is given. Shared by the ``"anneal"`` (paper's
    Algorithm 1) and ``"quality"`` strategies.
    """

    def __init__(self, img, hist, search_range, criterion, ground_truth=None, **criterion_kw):
        from petrou.objectives.entropy import _ClassTable

        self.img = np.asarray(img)
        self.lo, self.hi = _effective_range(hist, search_range)
        self.table = _ClassTable(hist)
        self.criterion, self.kw = criterion, criterion_kw
        self.gt, self.invert_gt = None, False
        if ground_truth is not None:
            gt = np.asarray(ground_truth)
            if gt.shape != self.img.shape:
                raise InvalidImageShapeError(f"ground_truth shape {gt.shape} != image shape {self.img.shape}.")
            fg = gt != 0
            if not fg.any() or fg.all():
                raise InvalidImageError("ground_truth must contain both foreground (non-zero) and background pixels.")
            # Segmentations are ``img > t`` (bright = foreground): flip a ground truth marking the dark class.
            self.gt, self.invert_gt = gt, bool(self.img[fg].mean() < self.img[~fg].mean())
        self._quality: dict[int, float] = {}

    def solve(self, p: float) -> tuple[int, float]:
        """``(t_opt(p), F(t_opt(p), p))``."""
        from petrou.objectives.entropy import _all_t_scores

        scores = _all_t_scores(self.criterion, self.table, p, **self.kw)[self.lo:self.hi]
        idx = int(np.argmax(scores))
        return self.lo + idx, float(scores[idx])

    def quality(self, t: int) -> float:
        """Higher is better: UM, or -ME with a ground truth. Cached per threshold."""
        if t not in self._quality:
            if self.gt is None:
                from petrou.metrics.uniformity import uniformity_measure

                self._quality[t] = uniformity_measure(self.img, t)
            else:
                from petrou.metrics.segmentation import misclassification_error

                self._quality[t] = -misclassification_error(self.img > t, self.gt, invert_gt=self.invert_gt)
        return self._quality[t]

    def result(self, name: str, p: float, optimizer: str) -> ThresholdResult:
        t, score = self.solve(p)
        q = self.quality(t)
        params: dict[str, float | int] = {name: p}
        if self.gt is None:
            params["uniformity"] = q
        else:
            params["error"] = -q
        return ThresholdResult(threshold=t, score=score, params=params, optimizer=optimizer)


def _quality_search(
    problem: _IndexProblem,
    name: str,
    bounds: tuple[float, float],
    step: float,
    optimizer: str,
    optimizer_config: dict[str, Any] | None,
) -> ThresholdResult:
    """
    ``*_strategy="quality"``: any stochastic optimizer over the index alone, ``t`` solved exactly.

    The optimizer sees ``-log(1 - UM)`` (or ``-log(ME)``) rather than UM / ME. The transform is
    strictly increasing in the quality, so it ranks candidates identically and changes no
    optimum; it only spreads values that differ in the 6th decimal (UM of nearby splits) to a
    scale on which SA's temperature is meaningful. Reported ``params`` are the raw UM / ME.
    """
    if optimizer not in _OPTIMIZERS:
        raise IncompatibleStrategyError(
            f"{name}_strategy='quality' searches {name} with a stochastic optimizer: choose optimizer in "
            f"{{{_STOCHASTIC}}} (got '{optimizer}')."
        )
    config = dict(optimizer_config or {})
    config.pop("t_step", None)  # t is solved exactly
    if optimizer == "sa":
        config.setdefault("T_init", "auto")  # Ben-Ameur (2004): T0 from the objective's own scale
    space = SearchSpace([{"name": name, "type": "float", "bounds": tuple(bounds), "step": step}])
    with_gt = problem.gt is not None

    def objective(state: np.ndarray) -> float:
        q = problem.quality(problem.solve(float(state[0]))[0])
        loss = -q if with_gt else 1.0 - q  # ME, or 1 - UM; both >= 0, lower is better
        return -float(np.log(max(loss, 1e-300)))

    best, _ = _run_optimizer(objective, space, optimizer, config)
    return problem.result(name, float(best[0]), optimizer)


_ANNEAL_DEFAULTS: dict[str, float] = {
    # Ferreira Júnior et al. (2025), Table 5.
    "r_init": 1.5, "d": 0.1, "T_init": 100.0, "T_min": 1e-3, "alpha": 0.99,
    "markov_length": 20, "max_iter": 100, "E_ref": 0.0, "UM_ref": 1.0,
}


def _anneal_r(
    problem: _IndexProblem,
    r_bounds: tuple[float, float],
    optimizer_config: dict[str, Any] | None,
) -> ThresholdResult:
    """
    Algorithm 1 of Ferreira Júnior et al. (2025): simulated annealing over ``r`` only, candidates
    ``r = r̂ + U(-d, d)`` kept inside ``r_bounds``, geometric cooling once per Markov chain, early
    stop when the error / UM reaches ``E_ref`` / ``UM_ref``. Returns the best segmentation visited.
    """
    config = dict(optimizer_config or {})
    seed = config.pop("seed", None)
    if "random_state" in config:
        if seed is not None:
            raise IncompatibleStrategyError("Pass either 'seed' or 'random_state' in optimizer_config, not both.")
        seed = config.pop("random_state")
    unknown = set(config) - set(_ANNEAL_DEFAULTS)
    if unknown:
        raise IncompatibleStrategyError(
            f"Unknown optimizer_config key(s) {sorted(unknown)} for r_strategy='anneal'. "
            f"Valid keys: {sorted(_ANNEAL_DEFAULTS)}, 'seed' / 'random_state'."
        )
    cfg = {**_ANNEAL_DEFAULTS, **config}
    r_lo, r_hi = (float(b) for b in r_bounds)
    if not 0.0 < r_lo < r_hi:
        raise ValueError(f"r_bounds must satisfy 0 < low < high, got {r_bounds}.")
    if cfg["d"] <= 0 or not 0 < cfg["alpha"] < 1 or cfg["T_init"] <= 0 or cfg["T_min"] <= 0:
        raise ValueError("optimizer_config needs d > 0, 0 < alpha < 1, T_init > 0 and T_min > 0.")
    if int(cfg["markov_length"]) < 1 or int(cfg["max_iter"]) < 0:
        raise ValueError("optimizer_config needs markov_length >= 1 and max_iter >= 0.")

    rng = np.random.default_rng(seed)
    with_gt = problem.gt is not None

    def judge(r: float) -> float:
        return problem.quality(problem.solve(r)[0])

    def good_enough(q: float) -> bool:
        return -q <= cfg["E_ref"] if with_gt else q >= cfg["UM_ref"]

    r_cur = float(np.clip(cfg["r_init"], r_lo, r_hi))
    q_cur = judge(r_cur)
    best_q, best_r = q_cur, r_cur

    temperature, i, done = float(cfg["T_init"]), 0, good_enough(q_cur)
    while not done and temperature > cfg["T_min"] and i < int(cfg["max_iter"]):
        for _ in range(int(cfg["markov_length"])):
            r_new = float(np.clip(r_cur + rng.uniform(-cfg["d"], cfg["d"]), r_lo, r_hi))
            q_new = judge(r_new)
            gain = q_new - q_cur
            if gain >= 0 or rng.random() < np.exp(gain / temperature):
                r_cur, q_cur = r_new, q_new
                if q_cur > best_q:
                    best_q, best_r = q_cur, r_cur
            if good_enough(q_cur):
                done = True
                break
        i += 1
        temperature *= cfg["alpha"]
    return problem.result("r", best_r, "sa")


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
    if "step" in config:  # pre-0.2 spelling; every other finder uses t_step
        warnings.warn("optimizer_config key 'step' is deprecated for find_otsu_threshold; use 't_step'.",
                      DeprecationWarning, stacklevel=2)
        config.setdefault("t_step", config.pop("step"))
    hist = _histogram(img_region)
    t, score, _ = _search(
        hist, search_range, optimizer, config,
        score_t=partial(otsu_criterion, hist), all_t=lambda: otsu_criterion(hist), step_default=10,
    )
    return ThresholdResult(threshold=t, score=score, optimizer=optimizer)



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
    hist = _histogram(img_region)
    t, score, _ = _search(hist, search_range, optimizer, optimizer_config,
                          score_t=partial(shannon_entropy, hist, add_log_noise=add_log_noise))
    return ThresholdResult(threshold=t, score=score, optimizer=optimizer)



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
    ground_truth: np.ndarray | None = None,
) -> ThresholdResult:
    """
    Find the Tsallis bi-level threshold.

    Parameters
    ----------
    img_region : np.ndarray
    q_strategy : {"automatic", "fixed", "optimize", "quality"}
        ``"automatic"``
            Estimate ``q`` analytically via :func:`tsallis_q_automatic`.
            Fast and parameter-free.  Compatible with all optimizers.
        ``"fixed"``
            Use ``q_fixed`` directly.  Compatible with all optimizers.
        ``"optimize"``
            Treat ``q`` as a free variable and co-optimize with ``t``.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}`` — exhaustive search
            cannot enumerate a continuous variable.
        ``"quality"``
            Choose ``q`` by the quality of the segmentation it produces: a stochastic optimizer
            searches ``q`` alone within ``q_bounds``; for each candidate the threshold
            ``t_opt(q) = argmax_t F(t, q)`` is solved exactly over ``search_range``, and the
            candidate is scored by the uniformity measure (or by misclassification error against
            ``ground_truth``). Same nested scheme as the long-range MASI paper's Algorithm 1.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``; with SA,
            ``T_init`` defaults to ``"auto"``. ``.params`` also reports ``"uniformity"`` /
            ``"error"``.
    q_fixed : float, optional
        Required when ``q_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
    search_range : (int, int)
        Threshold search bounds ``[lo, hi)``.
    q_bounds : (float, float)
        Bounds for ``q`` when ``q_strategy="optimize"`` or ``"quality"``.
    q_step : float
        Gaussian σ for ``q`` perturbation in SA / PSO / PSOLF.
    add_log_noise : bool
        Add ε = 1e-12 inside log.  Recommended with ``q_strategy="optimize"``.
    optimizer_config : dict, optional
        Extra SA key: ``t_step`` (default 5).
        Extra PSO / PSOLF keys: ``n_particles``, ``max_iterations``.
        Extra HHO / DE keys: ``population_size``, ``max_iter``.

    ground_truth : np.ndarray, optional
        Reference segmentation, same shape as ``img_region``, for ``q_strategy="quality"``:
        candidates are then judged by misclassification error instead of the uniformity measure.
        Either polarity works — the brighter class is taken as foreground.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"q": <value>}``.
    """
    _check_strategy(q_strategy, ("automatic", "fixed", "optimize", "quality"), "q_strategy")
    hist = _histogram(img_region)

    if q_strategy == "quality":
        problem = _IndexProblem(img_region, hist, search_range, "tsallis", ground_truth, add_log_noise=add_log_noise)
        return _quality_search(problem, "q", q_bounds, q_step, optimizer, optimizer_config)

    if q_strategy == "optimize":
        t, score, q = _search(
            hist, search_range, optimizer, optimizer_config,
            joint=("q", q_bounds, q_step, lambda q, t: tsallis_entropy(hist, q, t, add_log_noise)),
        )
        return ThresholdResult(threshold=t, score=score, params={"q": q}, optimizer=optimizer)

    q = tsallis_q_automatic(hist)[0] if q_strategy == "automatic" else _require(q_fixed, "q_strategy", "q_fixed")
    t, score, _ = _search(hist, search_range, optimizer, optimizer_config,
                          score_t=partial(tsallis_entropy, hist, q, add_log_noise=add_log_noise))
    return ThresholdResult(threshold=t, score=score, params={"q": q}, optimizer=optimizer)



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
    ground_truth: np.ndarray | None = None,
) -> ThresholdResult:
    """
    Find the MASI bi-level threshold.

    Parameters
    ----------
    img_region : np.ndarray
    r_strategy : {"adaptive", "fixed", "optimize", "quality"}
        ``"adaptive"``
            Estimate ``r`` from ``argmax(hist) / max(pixel_value)``.
            Fast.  Compatible with all optimizers.
        ``"fixed"``
            Use ``r_fixed`` directly.  Compatible with all optimizers.
        ``"optimize"``
            Co-optimize ``r`` and ``t`` jointly.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``.
        ``"quality"``
            Choose ``r`` by the quality of the segmentation it produces: a stochastic optimizer
            searches ``r`` alone within ``r_bounds``; for each candidate the threshold
            ``t_opt(r) = argmax_t F(t, r)`` is solved exactly over ``search_range``, and the
            candidate is scored by the uniformity measure (or by misclassification error against
            ``ground_truth``). Same nested scheme as the long-range MASI paper's Algorithm 1.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``; with SA,
            ``T_init`` defaults to ``"auto"``. ``.params`` also reports ``"uniformity"`` /
            ``"error"``.
    r_fixed : float, optional
        Required when ``r_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
    search_range : (int, int)
    r_bounds : (float, float)
    r_step : float
    add_log_noise : bool
    optimizer_config : dict, optional

    ground_truth : np.ndarray, optional
        Reference segmentation, same shape as ``img_region``, for ``r_strategy="quality"``:
        candidates are then judged by misclassification error instead of the uniformity measure.
        Either polarity works — the brighter class is taken as foreground.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"r": <value>}``.
    """
    _check_strategy(r_strategy, ("adaptive", "fixed", "optimize", "quality"), "r_strategy")
    hist = _histogram(img_region)

    if r_strategy == "quality":
        problem = _IndexProblem(img_region, hist, search_range, "masi", ground_truth, add_log_noise=add_log_noise)
        return _quality_search(problem, "r", r_bounds, r_step, optimizer, optimizer_config)

    if r_strategy == "optimize":
        t, score, r = _search(
            hist, search_range, optimizer, optimizer_config,
            joint=("r", r_bounds, r_step, lambda r, t: masi_entropy(hist, r, t, add_log_noise)),
        )
        return ThresholdResult(threshold=t, score=score, params={"r": r}, optimizer=optimizer)

    r = masi_r_adaptive(hist, img_region) if r_strategy == "adaptive" else _require(r_fixed, "r_strategy", "r_fixed")
    t, score, _ = _search(hist, search_range, optimizer, optimizer_config,
                          score_t=partial(masi_entropy, hist, r, add_log_noise=add_log_noise))
    return ThresholdResult(threshold=t, score=score, params={"r": r}, optimizer=optimizer)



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
    ground_truth: np.ndarray | None = None,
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
    alpha_strategy : {"fixed", "optimize", "quality"}
        ``"fixed"``
            Use ``alpha_fixed`` directly.
        ``"optimize"``
            Treat ``alpha`` as a free variable and co-optimize with ``t``.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}`` —
            exhaustive search cannot enumerate a continuous variable.
        ``"quality"``
            Choose ``alpha`` by the quality of the segmentation it produces: a stochastic optimizer
            searches ``alpha`` alone within ``alpha_bounds``; for each candidate the threshold
            ``t_opt(alpha) = argmax_t F(t, alpha)`` is solved exactly over ``search_range``, and the
            candidate is scored by the uniformity measure (or by misclassification error against
            ``ground_truth``). Same nested scheme as the long-range MASI paper's Algorithm 1.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``; with SA,
            ``T_init`` defaults to ``"auto"``. ``.params`` also reports ``"uniformity"`` /
            ``"error"``.
    alpha_fixed : float
        Renyi entropic order, used when ``alpha_strategy="fixed"``. Must not
        equal ``1`` — values very close to 1 fall back to the Shannon limit
        automatically. Default ``0.7`` per Sahoo et al.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
    search_range : (int, int)
        Threshold search bounds ``[lo, hi)``.
    alpha_bounds : (float, float)
        Bounds for ``alpha`` when ``alpha_strategy="optimize"`` or ``"quality"``.
    alpha_step : float
        Gaussian σ for ``alpha`` perturbation in SA / PSO / PSOLF.
    add_log_noise : bool
        Add ε = 1e-12 inside log. Default ``True`` — Renyi logs at every
        ``alpha``, not just the Shannon limit.
    optimizer_config : dict, optional
        Extra SA key: ``t_step`` (default 5).
        Extra PSO / PSOLF keys: ``n_particles``, ``max_iterations``.
        Extra HHO / DE keys: ``population_size``, ``max_iter``.

    ground_truth : np.ndarray, optional
        Reference segmentation, same shape as ``img_region``, for ``alpha_strategy="quality"``:
        candidates are then judged by misclassification error instead of the uniformity measure.
        Either polarity works — the brighter class is taken as foreground.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"alpha": <value>}``.
    """
    _check_strategy(alpha_strategy, ("fixed", "optimize", "quality"), "alpha_strategy")
    hist = _histogram(img_region)

    if alpha_strategy == "quality":
        problem = _IndexProblem(img_region, hist, search_range, "renyi", ground_truth, add_log_noise=add_log_noise)
        return _quality_search(problem, "alpha", alpha_bounds, alpha_step, optimizer, optimizer_config)

    if alpha_strategy == "optimize":
        t, score, alpha = _search(
            hist, search_range, optimizer, optimizer_config,
            joint=("alpha", alpha_bounds, alpha_step, lambda a, t: renyi_entropy(hist, a, t, add_log_noise)),
        )
        return ThresholdResult(threshold=t, score=score, params={"alpha": alpha}, optimizer=optimizer)

    alpha = float(alpha_fixed)
    t, score, _ = _search(hist, search_range, optimizer, optimizer_config,
                          score_t=partial(renyi_entropy, hist, alpha, add_log_noise=add_log_noise))
    return ThresholdResult(threshold=t, score=score, params={"alpha": alpha}, optimizer=optimizer)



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
    ground_truth: np.ndarray | None = None,
) -> ThresholdResult:
    """
    Find the Kaniadakis bi-level threshold (Lei & Fan, Soft Computing 24:7305–7318, 2020,
    doi:10.1007/s00500-019-04351-2).

    ``kappa`` is either fixed, chosen by segmentation quality (``"quality"``) or co-optimized
    with ``t`` (``"optimize"``), with the same strategies as Tsallis / MASI / Renyi.

    Parameters
    ----------
    img_region : np.ndarray
    kappa_strategy : {"fixed", "optimize", "quality"}
        ``"fixed"``
            Use ``kappa_fixed`` directly.
        ``"optimize"``
            Treat ``kappa`` as a free variable and co-optimize with ``t``.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``.
        ``"quality"``
            Choose ``kappa`` by the quality of the segmentation it produces: a stochastic optimizer
            searches ``kappa`` alone within ``kappa_bounds``; for each candidate the threshold
            ``t_opt(kappa) = argmax_t F(t, kappa)`` is solved exactly over ``search_range``, and the
            candidate is scored by the uniformity measure (or by misclassification error against
            ``ground_truth``). Same nested scheme as the long-range MASI paper's Algorithm 1.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``; with SA,
            ``T_init`` defaults to ``"auto"``. ``.params`` also reports ``"uniformity"`` /
            ``"error"``.
    kappa_fixed : float
        Kaniadakis index, ``0 < kappa < 1``, used when ``kappa_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
    search_range : (int, int)
    kappa_bounds : (float, float)
        Bounds for ``kappa`` when ``kappa_strategy="optimize"`` or ``"quality"``, kept inside
        ``(0, 1)`` per the definition of Kaniadakis entropy.
    kappa_step : float
    optimizer_config : dict, optional
        Extra SA key: ``t_step`` (default 5).
        Extra PSO / PSOLF keys: ``n_particles``, ``max_iterations``.
        Extra HHO / DE keys: ``population_size``, ``max_iter``.

    ground_truth : np.ndarray, optional
        Reference segmentation, same shape as ``img_region``, for ``kappa_strategy="quality"``:
        candidates are then judged by misclassification error instead of the uniformity measure.
        Either polarity works — the brighter class is taken as foreground.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"kappa": <value>}``.
    """
    _check_strategy(kappa_strategy, ("fixed", "optimize", "quality"), "kappa_strategy")
    hist = _histogram(img_region)

    if kappa_strategy == "quality":
        problem = _IndexProblem(img_region, hist, search_range, "kaniadakis", ground_truth)
        return _quality_search(problem, "kappa", kappa_bounds, kappa_step, optimizer, optimizer_config)

    if kappa_strategy == "optimize":
        t, score, kappa = _search(
            hist, search_range, optimizer, optimizer_config,
            joint=("kappa", kappa_bounds, kappa_step, lambda k, t: kaniadakis_entropy(hist, k, t)),
        )
        return ThresholdResult(threshold=t, score=score, params={"kappa": kappa}, optimizer=optimizer)

    kappa = float(kappa_fixed)
    t, score, _ = _search(hist, search_range, optimizer, optimizer_config,
                          score_t=partial(kaniadakis_entropy, hist, kappa))
    return ThresholdResult(threshold=t, score=score, params={"kappa": kappa}, optimizer=optimizer)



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
    img_region = np.asarray(img_region)
    if img_region.ndim != 2:
        raise InvalidImageShapeError(
            f"find_ncut_threshold needs a 2-D image (got shape {img_region.shape}) "
            "— the graph is built from pixel spatial layout, not just the histogram."
        )
    hist = _histogram(img_region)  # validates grey levels before they index the 256x256 matrix
    gray_i, gray_j, dist_sq = ncut_edges(img_region.astype(np.int64), r)
    M = ncut_weight_matrix(gray_i, gray_j, dist_sq, d_i=float(d_i), d_x=float(d_x))
    t, score, _ = _search(hist, search_range, optimizer, optimizer_config,
                          score_t=partial(ncut_criterion, M), all_t=lambda: ncut_criterion(M))
    return ThresholdResult(threshold=t, score=score, optimizer=optimizer)



# ---------------------------------------------------------------------------
# Masi-Shannon Long-Range Correlation
# ---------------------------------------------------------------------------

def find_long_range_shannon_masi_threshold(
    img_region: np.ndarray,
    *,
    masi_side: str = "foreground",
    r_strategy: str = "anneal",
    r_fixed: float | None = None,
    optimizer: str = "sa",
    search_range: tuple[int, int] = (1, 255),
    r_bounds: tuple[float, float] = (0.01, 3.0),
    r_step: float = 0.05,
    add_log_noise: bool = True,
    optimizer_config: dict[str, Any] | None = None,
    ground_truth: np.ndarray | None = None,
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

    No closed-form or adaptive estimate for ``r`` is proposed in the paper; ``r`` is searched
    for by simulated annealing (the paper's Algorithm 1), which is the default here
    (``r_strategy="anneal"``): SA moves over ``r`` only, the threshold ``t_opt(r)`` is solved
    exactly for every candidate ``r``, and each candidate is judged by the quality of the
    segmentation it produces — misclassification error against ``ground_truth`` when one is
    given, the uniformity measure (UM) otherwise. Defaults follow the paper's Table 5.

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
    r_strategy : {"anneal", "fixed", "optimize", "quality"}
        ``"anneal"`` (default)
            The paper's Algorithm 1 (see above). Requires ``optimizer="sa"``.
            ``optimizer_config`` keys and defaults (Table 5): ``r_init=1.5`` (initial guess
            r̂), ``d=0.1`` (candidates ``r = r̂ + U(-d, d)``), ``T_init=100``, ``T_min=1e-3``,
            ``alpha=0.99`` (geometric cooling once per Markov chain), ``markov_length=20``,
            ``max_iter=100`` (number of temperature levels), ``E_ref=0.0`` / ``UM_ref=1.0``
            (stop as soon as the error / UM reaches them), plus ``seed`` / ``random_state``.
            Candidates are kept inside ``r_bounds``; the best segmentation visited is returned.
        ``"fixed"``
            Use ``r_fixed`` directly (the paper's ``fix_par = 0``). Compatible with all
            optimizers, including ``"exhaustive"``.
        ``"optimize"``
            Co-optimize ``(r, t)`` jointly on the criterion value itself with any stochastic
            optimizer (``"sa"``, ``"pso"``, ``"psolf"``, ``"hho"``, ``"de"``).
        ``"quality"``
            Choose ``r`` by the quality of the segmentation it produces: a stochastic optimizer
            searches ``r`` alone within ``r_bounds``; for each candidate the threshold
            ``t_opt(r) = argmax_t F(t, r)`` is solved exactly over ``search_range``, and the
            candidate is scored by the uniformity measure (or by misclassification error against
            ``ground_truth``). Same nested scheme as the long-range MASI paper's Algorithm 1.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``; with SA,
            ``T_init`` defaults to ``"auto"``. ``.params`` also reports ``"uniformity"`` /
            ``"error"``.
    r_fixed : float, optional
        Required when ``r_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
        Defaults to ``"sa"`` here (see above), not ``"exhaustive"``.
    search_range : (int, int)
        ``[lo, hi)`` inclusive-exclusive threshold interval.
    r_bounds : (float, float)
        Bounds for ``r`` when ``r_strategy`` is ``"anneal"``, ``"optimize"`` or ``"quality"``.
    r_step : float
        Gaussian sigma for ``r`` perturbation with ``r_strategy`` ``"optimize"`` or ``"quality"``.
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0).
    optimizer_config : dict, optional
        With ``r_strategy="anneal"``, the keys listed above; otherwise the same keys as every
        other bi-level finder — see module docstring.
    ground_truth : np.ndarray, optional
        Reference segmentation, same shape as ``img_region``, for ``r_strategy`` ``"anneal"`` or
        ``"quality"``: candidates are then judged by misclassification error instead of the
        uniformity measure. Either polarity works — the brighter class is taken as foreground.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"r": <value>}``; with ``r_strategy`` ``"anneal"`` or ``"quality"``
        also ``"uniformity"`` (or ``"error"`` when ``ground_truth`` is given) of the returned split.
    """
    _check_side(masi_side, "masi_side")
    _check_strategy(r_strategy, ("anneal", "fixed", "optimize", "quality"), "r_strategy")
    hist = _histogram(img_region)

    if r_strategy == "quality":
        problem = _IndexProblem(img_region, hist, search_range, "long_range_masi", ground_truth,
                                side=masi_side, add_log_noise=add_log_noise)
        return _quality_search(problem, "r", r_bounds, r_step, optimizer, optimizer_config)

    if r_strategy == "anneal":
        if optimizer != "sa":
            raise IncompatibleStrategyError(
                f"r_strategy='anneal' is simulated annealing over r (optimizer='sa'); got optimizer='{optimizer}'. "
                "Use r_strategy='quality' to search r with the other optimizers."
            )
        problem = _IndexProblem(img_region, hist, search_range, "long_range_masi", ground_truth,
                                side=masi_side, add_log_noise=add_log_noise)
        return _anneal_r(problem, r_bounds, optimizer_config)

    if r_strategy == "optimize":
        t, score, r = _search(
            hist, search_range, optimizer, optimizer_config,
            joint=("r", r_bounds, r_step,
                   lambda r, t: long_range_correlation_shannon_masi(hist, r, t, masi_side, add_log_noise)),
        )
        return ThresholdResult(threshold=t, score=score, params={"r": r}, optimizer=optimizer)

    r = _require(r_fixed, "r_strategy", "r_fixed")
    t, score, _ = _search(
        hist, search_range, optimizer, optimizer_config,
        score_t=partial(long_range_correlation_shannon_masi, hist, r, masi_side=masi_side,
                        add_log_noise=add_log_noise),
    )
    return ThresholdResult(threshold=t, score=score, params={"r": r}, optimizer=optimizer)



# ---------------------------------------------------------------------------
# Tsallis-Shannon Long-Range Correlation
# ---------------------------------------------------------------------------

def find_long_range_shannon_tsallis_threshold(
    img_region: np.ndarray,
    *,
    tsallis_side: str = "foreground",
    q_strategy: str = "quality",
    q_fixed: float | None = None,
    optimizer: str = "sa",
    search_range: tuple[int, int] = (1, 255),
    q_bounds: tuple[float, float] = (0.01, 3.0),
    q_step: float = 0.05,
    add_log_noise: bool = False,
    optimizer_config: dict[str, Any] | None = None,
    ground_truth: np.ndarray | None = None,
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
    MASI sibling. Accordingly ``q_strategy`` defaults to ``"quality"`` — ``q``
    chosen by the quality of the segmentation it produces, the same nested
    scheme as the MASI sibling's Algorithm 1 — and ``optimizer`` defaults to
    ``"sa"``; every other stochastic optimizer in this library (``"pso"``,
    ``"psolf"``, ``"hho"``, ``"de"``) works too.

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
    q_strategy : {"fixed", "optimize", "quality"}
        ``"fixed"``
            Use ``q_fixed`` directly. Compatible with all optimizers,
            including ``"exhaustive"``.
        ``"optimize"``
            Treat ``q`` as a free variable and co-optimize with ``t``.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``.
        ``"quality"`` (default)
            Choose ``q`` by the quality of the segmentation it produces: a stochastic optimizer
            searches ``q`` alone within ``q_bounds``; for each candidate the threshold
            ``t_opt(q) = argmax_t F(t, q)`` is solved exactly over ``search_range``, and the
            candidate is scored by the uniformity measure (or by misclassification error against
            ``ground_truth``). Same nested scheme as the long-range MASI paper's Algorithm 1.
            Requires ``optimizer`` in ``{"sa", "pso", "psolf", "hho", "de"}``; with SA,
            ``T_init`` defaults to ``"auto"``. ``.params`` also reports ``"uniformity"`` /
            ``"error"``.
    q_fixed : float, optional
        Required when ``q_strategy="fixed"``.
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
        Defaults to ``"sa"`` here (see above), not ``"exhaustive"``.
    search_range : (int, int)
        ``[lo, hi)`` inclusive-exclusive threshold interval.
    q_bounds : (float, float)
        Bounds for ``q`` when ``q_strategy="optimize"`` or ``"quality"``.
    q_step : float
        Gaussian sigma for ``q`` perturbation in SA / PSO / PSOLF.
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0). Default
        ``False``, matching :func:`~petrou.objectives.entropy.tsallis_entropy`.
    optimizer_config : dict, optional
        Same keys as every other bi-level finder — see module docstring.

    ground_truth : np.ndarray, optional
        Reference segmentation, same shape as ``img_region``, for ``q_strategy="quality"``:
        candidates are then judged by misclassification error instead of the uniformity measure.
        Either polarity works — the brighter class is taken as foreground.

    Returns
    -------
    ThresholdResult
        ``.params`` contains ``{"q": <value>}``.
    """
    _check_side(tsallis_side, "tsallis_side")
    _check_strategy(q_strategy, ("fixed", "optimize", "quality"), "q_strategy")
    hist = _histogram(img_region)

    if q_strategy == "quality":
        problem = _IndexProblem(img_region, hist, search_range, "long_range_tsallis", ground_truth,
                                side=tsallis_side, add_log_noise=add_log_noise)
        return _quality_search(problem, "q", q_bounds, q_step, optimizer, optimizer_config)

    if q_strategy == "optimize":
        t, score, q = _search(
            hist, search_range, optimizer, optimizer_config,
            joint=("q", q_bounds, q_step,
                   lambda q, t: long_range_correlation_shannon_tsallis(hist, q, t, tsallis_side, add_log_noise)),
        )
        return ThresholdResult(threshold=t, score=score, params={"q": q}, optimizer=optimizer)

    q = _require(q_fixed, "q_strategy", "q_fixed")
    t, score, _ = _search(
        hist, search_range, optimizer, optimizer_config,
        score_t=partial(long_range_correlation_shannon_tsallis, hist, q, tsallis_side=tsallis_side,
                        add_log_noise=add_log_noise),
    )
    return ThresholdResult(threshold=t, score=score, params={"q": q}, optimizer=optimizer)
