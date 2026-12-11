"""
petrou.objectives.variance
===========================
Variance-based thresholding objective: Otsu's between-class variance.

A single function ``otsu_criterion`` handles both use cases:

* ``t=None`` — vectorised: O(256) NumPy pass returning all variances at once.
  Used by ``find_otsu_threshold(optimizer="exhaustive")``.

* ``t=int``  — pointwise scalar for SA / PSO objective functions; it is
  literally ``otsu_criterion(hist)[t]``, so both modes agree exactly.

Splits with an empty class score 0. Emptiness is decided on the pixel counts,
not on ``1 - cumsum(p)`` (which is ~1e-16, not 0, past the last occupied bin).
"""

from __future__ import annotations

import numpy as np

__all__ = ["otsu_criterion"]


def otsu_criterion(
    hist: np.ndarray,
    t: int | None = None,
) -> float | np.ndarray:
    """
    Between-class variance (Otsu criterion).

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
        Absolute-frequency histogram.
    t : int or None
        * ``None`` — return an ``np.ndarray`` of shape ``(256,)`` with
          the between-class variance for every candidate threshold.
          Index ``i`` corresponds to threshold ``t = i``.
        * ``int``  — return the scalar variance for threshold ``t``.

    Returns
    -------
    float or np.ndarray
        Higher value = better threshold in both modes.

    Notes
    -----
    The vectorised path (``t=None``) is an O(256) cumulative-sum computation
    with no Python loop — always prefer it over 255 individual calls when
    doing exhaustive search.
    """
    counts = np.asarray(hist, dtype=np.float64)
    total = counts.sum()
    if total == 0:
        return np.zeros(counts.size) if t is None else 0.0

    # sigma_B^2(t) = (mu_T * w0 - mu)^2 / (w0 * (1 - w0)), the closed form of w0*w1*(mu0 - mu1)^2.
    p = counts / total
    w0 = np.cumsum(p)
    mu = np.cumsum(p * np.arange(counts.size))
    n_a = np.cumsum(counts)                    # integer counts: emptiness is decided exactly
    valid = (n_a > 0) & (n_a < total)
    sigma = np.zeros(counts.size)
    sigma[valid] = (mu[-1] * w0[valid] - mu[valid]) ** 2 / (w0[valid] * (1.0 - w0[valid]))
    return sigma if t is None else float(sigma[t])
