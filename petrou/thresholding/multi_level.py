"""
petrou.thresholding.multi_level
================================
Multi-level thresholding via recursive bi-level splitting.

A single engine :func:`_multilevel_engine` drives all criteria.  It receives
any ``threshold_finder`` callable with the signature::

    threshold_finder(img_region: np.ndarray) -> ThresholdResult

and is therefore criterion-agnostic — adding a new criterion to
``bi_level.py`` automatically makes it available here.

Algorithm
---------
The engine performs ``k − 1`` splits to produce ``k`` classes:

1. Start with the full image as a single region.
2. Apply the threshold finder to the current region list.
3. Each split adds one threshold and two sub-regions.
4. Repeat until ``k − 1`` thresholds are collected.

``k`` can be any integer ≥ 2 (no longer restricted to powers of 2).
"""

from __future__ import annotations

import warnings
from functools import partial
from typing import Any

import numpy as np

from petrou.exceptions import DegenerateRegionError
from petrou.thresholding.bi_level import (
    ThresholdResult,
    find_kaniadakis_threshold,
    find_masi_threshold,
    find_otsu_threshold,
    find_renyi_threshold,
    find_shannon_threshold,
    find_tsallis_threshold,
)

__all__ = [
    "multilevel_otsu",
    "multilevel_shannon",
    "multilevel_tsallis",
    "multilevel_masi",
    "multilevel_renyi",
    "multilevel_kaniadakis",
]


def _multilevel_engine(
    img: np.ndarray,
    k: int,
    threshold_finder,
) -> tuple[np.ndarray, dict]:
    """
    Generic multi-level thresholding engine.

    Parameters
    ----------
    img : np.ndarray
        Grayscale image, any shape.
    k : int
        Number of output intensity classes (k ≥ 2).
    threshold_finder : Callable[[np.ndarray], ThresholdResult]

    Returns
    -------
    segmented : np.ndarray, same shape as ``img``, dtype float32
        Each pixel replaced by the mean intensity of its class.
    info : dict
        ``{"thresholds": list[int]}`` — sorted list of the k−1 thresholds.
    """
    if k < 2:
        raise ValueError(f"k must be ≥ 2, got {k}.")

    regions: list[np.ndarray] = [img.ravel()]
    thresholds: list[int] = []

    # Breadth-first splitting. Each pass either adds a threshold or retires a region (single grey
    # level -> DegenerateRegionError, or a repeated threshold), so the loop always terminates; a
    # region that cannot be split is a final class and is dropped from the work list.
    while len(thresholds) < k - 1 and regions:
        next_regions: list[np.ndarray] = []
        for region in regions:
            if len(thresholds) >= k - 1:
                break
            try:
                result: ThresholdResult = threshold_finder(img_region=region)
            except DegenerateRegionError:
                continue
            t = result.threshold
            if t in thresholds:  # cannot happen with _effective_range, kept as a guard
                continue
            thresholds.append(t)
            next_regions.extend(r for r in (region[region <= t], region[region > t]) if r.size)
        regions = next_regions

    if len(thresholds) < k - 1:
        warnings.warn(
            f"Only {len(thresholds)} of the {k - 1} requested thresholds exist: the image has too few "
            "distinct grey levels to form more classes.",
            RuntimeWarning, stacklevel=3,
        )
    if not thresholds:
        return img.astype(np.float32), {"thresholds": []}

    ts = sorted(thresholds)
    flat = img.ravel().astype(np.float32)
    out = np.empty_like(flat)

    # class 0 — pixels ≤ ts[0]
    m = flat <= ts[0]
    out[m] = flat[m].mean() if m.any() else 0.0

    # intermediate classes
    for i in range(len(ts) - 1):
        m = (flat > ts[i]) & (flat <= ts[i + 1])
        out[m] = flat[m].mean() if m.any() else (ts[i] + ts[i + 1]) / 2.0

    # last class — pixels > ts[-1]
    m = flat > ts[-1]
    out[m] = flat[m].mean() if m.any() else 255.0

    return out.reshape(img.shape), {"thresholds": ts}


# ---------------------------------------------------------------------------
# Public wrappers
# ---------------------------------------------------------------------------

def multilevel_otsu(
    img: np.ndarray,
    k: int,
    *,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (0, 255),
    optimizer_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Multi-level Otsu thresholding.

    Parameters
    ----------
    img : np.ndarray
    k : int
        Number of output classes (k ≥ 2).
    optimizer : {"exhaustive", "sa", "pso", "psolf", "hho", "de"}
    search_range : (int, int)
    optimizer_config : dict, optional

    Returns
    -------
    segmented : np.ndarray
    info : dict — ``{"thresholds": list[int]}``
    """
    finder = partial(find_otsu_threshold, optimizer=optimizer,
                     search_range=search_range, optimizer_config=optimizer_config)
    return _multilevel_engine(img, k, finder)


def multilevel_shannon(
    img: np.ndarray,
    k: int,
    *,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    add_log_noise: bool = True,
    optimizer_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Multi-level Shannon entropy thresholding.

    All parameters mirror :func:`~petrou.thresholding.bi_level.find_shannon_threshold`.

    Returns
    -------
    segmented : np.ndarray
    info : dict — ``{"thresholds": list[int]}``
    """
    finder = partial(
        find_shannon_threshold,
        optimizer=optimizer, search_range=search_range,
        add_log_noise=add_log_noise, optimizer_config=optimizer_config,
    )
    return _multilevel_engine(img, k, finder)


def multilevel_tsallis(
    img: np.ndarray,
    k: int,
    *,
    q_strategy: str = "automatic",
    q_fixed: float | None = None,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    q_bounds: tuple[float, float] = (0.01, 3.0),
    q_step: float = 0.05,
    add_log_noise: bool = False,
    optimizer_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Multi-level Tsallis entropy thresholding.

    All parameters mirror :func:`~petrou.thresholding.bi_level.find_tsallis_threshold`.
    With ``q_strategy="quality"`` each recursive split is judged by the uniformity measure of
    the region being split (``ground_truth`` is not available here).

    Returns
    -------
    segmented : np.ndarray
    info : dict — ``{"thresholds": list[int]}``
    """
    finder = partial(
        find_tsallis_threshold,
        q_strategy=q_strategy, q_fixed=q_fixed, optimizer=optimizer,
        search_range=search_range, q_bounds=q_bounds, q_step=q_step,
        add_log_noise=add_log_noise, optimizer_config=optimizer_config,
    )
    return _multilevel_engine(img, k, finder)


def multilevel_masi(
    img: np.ndarray,
    k: int,
    *,
    r_strategy: str = "adaptive",
    r_fixed: float | None = None,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    r_bounds: tuple[float, float] = (0.01, 3.0),
    r_step: float = 0.05,
    add_log_noise: bool = True,
    optimizer_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Multi-level MASI entropy thresholding.

    All parameters mirror :func:`~petrou.thresholding.bi_level.find_masi_threshold`.
    With ``r_strategy="quality"`` each recursive split is judged by the uniformity measure of
    the region being split (``ground_truth`` is not available here).

    Returns
    -------
    segmented : np.ndarray
    info : dict — ``{"thresholds": list[int]}``
    """
    finder = partial(
        find_masi_threshold,
        r_strategy=r_strategy, r_fixed=r_fixed, optimizer=optimizer,
        search_range=search_range, r_bounds=r_bounds, r_step=r_step,
        add_log_noise=add_log_noise, optimizer_config=optimizer_config,
    )
    return _multilevel_engine(img, k, finder)


def multilevel_renyi(
    img: np.ndarray,
    k: int,
    *,
    alpha_strategy: str = "fixed",
    alpha_fixed: float = 0.7,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    alpha_bounds: tuple[float, float] = (0.01, 3.0),
    alpha_step: float = 0.05,
    add_log_noise: bool = True,
    optimizer_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Multi-level Renyi entropy thresholding.

    All parameters mirror :func:`~petrou.thresholding.bi_level.find_renyi_threshold`.
    With ``alpha_strategy="quality"`` each recursive split is judged by the uniformity measure of
    the region being split (``ground_truth`` is not available here).

    Returns
    -------
    segmented : np.ndarray
    info : dict — ``{"thresholds": list[int]}``
    """
    finder = partial(
        find_renyi_threshold,
        alpha_strategy=alpha_strategy, alpha_fixed=alpha_fixed, optimizer=optimizer,
        search_range=search_range, alpha_bounds=alpha_bounds, alpha_step=alpha_step,
        add_log_noise=add_log_noise, optimizer_config=optimizer_config,
    )
    return _multilevel_engine(img, k, finder)


def multilevel_kaniadakis(
    img: np.ndarray,
    k: int,
    *,
    kappa_strategy: str = "fixed",
    kappa_fixed: float = 0.8,
    optimizer: str = "exhaustive",
    search_range: tuple[int, int] = (1, 255),
    kappa_bounds: tuple[float, float] = (0.01, 0.99),
    kappa_step: float = 0.05,
    optimizer_config: dict[str, Any] | None = None,
) -> tuple[np.ndarray, dict]:
    """
    Multi-level Kaniadakis entropy thresholding.

    All parameters mirror :func:`~petrou.thresholding.bi_level.find_kaniadakis_threshold`.
    With ``kappa_strategy="quality"`` each recursive split is judged by the uniformity measure of
    the region being split (``ground_truth`` is not available here).

    Returns
    -------
    segmented : np.ndarray
    info : dict — ``{"thresholds": list[int]}``
    """
    finder = partial(
        find_kaniadakis_threshold,
        kappa_strategy=kappa_strategy, kappa_fixed=kappa_fixed, optimizer=optimizer,
        search_range=search_range, kappa_bounds=kappa_bounds, kappa_step=kappa_step,
        optimizer_config=optimizer_config,
    )
    return _multilevel_engine(img, k, finder)
