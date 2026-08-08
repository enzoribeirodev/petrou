"""
petrou.optimization._levy
==========================
Mantegna's algorithm for drawing Levy-distributed step lengths.

Shared by every optimizer that uses Levy flight (``PSOLF``, ``HHO``, and any
future variant) so the formula lives in exactly one place instead of being
copy-pasted per file.
"""

from __future__ import annotations

import math

import numpy as np

__all__ = ["mantegna_levy_step"]


def mantegna_levy_step(
    beta: float,
    rng: np.random.Generator,
    size: int | tuple[int, ...] | None = None,
) -> float | np.ndarray:
    """
    Draw a Levy-distributed step (scalar, or an array of ``size``) via Mantegna's algorithm.

    ``u`` is drawn from ``N(0, sigma_u**2)``, with ``sigma_u`` chosen so the
    ratio below follows a symmetric Levy stable distribution with stability
    index ``beta``; ``v`` is drawn from the standard normal.

    Parameters
    ----------
    beta : float
        Levy stability index, ``0 < beta <= 2``.
    rng : np.random.Generator
    size : int, tuple[int, ...], or None
        Shape of the returned step. ``None`` (default) returns a scalar.

    Returns
    -------
    float or np.ndarray
        ``0.01 * u / |v|**(1/beta)``.
    """
    num = math.gamma(1.0 + beta) * math.sin(math.pi * beta / 2.0)
    den = math.gamma((1.0 + beta) / 2.0) * beta * 2.0 ** ((beta - 1.0) / 2.0)
    sigma_u = (num / den) ** (1.0 / beta)
    u = rng.normal(0.0, sigma_u, size=size)
    v = rng.normal(0.0, 1.0, size=size)
    return 0.01 * u / (np.abs(v) ** (1.0 / beta))
