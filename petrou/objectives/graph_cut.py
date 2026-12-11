"""
petrou.objectives.graph_cut
=============================
Normalized graph-cut thresholding objective (Tao, Jin & Liu, 2007,
"A New Image Thresholding Method Based on Graph Cuts", ICASSP).

The image is treated as a weighted graph with one node per pixel, edges
only between spatially close pixels, and edge weight decaying with both
intensity difference and spatial distance::

    w(u, v) = exp(-|F(u) - F(v)|^2 / d_I - |X(u) - X(v)|^2 / d_X)   if ||X(u)-X(v)||_2 < r
            = 0                                                     otherwise

Splitting gray levels at t into A = {0..t}, B = {t+1..255}, the criterion
is the normalized cut

    Ncut(t) = cut(A,B) / (asso(A,A) + cut(A,B)) + cut(A,B) / (asso(B,B) + cut(A,B))

which the paper minimises. Rather than the N x N pixel adjacency matrix,
the paper's key trick is that every term above only needs the 256 x 256
matrix M where ``M[i, j] = cut(V_i, V_j)`` — the total edge weight between
all pixels of gray level i and all pixels of gray level j — because pixels
of the same gray level are interchangeable for this criterion. M is fixed
size regardless of image resolution, so Ncut(t) can be swept for every t
with one 2-D cumulative sum, the same style as ``otsu_criterion``.

Building M is split into two steps so trying several (d_I, d_X) by hand
never re-scans the image: :func:`ncut_edges` finds which pixel pairs are
close enough to be connected (the expensive, weight-independent part,
done once), and :func:`ncut_weight_matrix` turns them into M for given
(d_I, d_X) (cheap, redone per call). d_I, d_X and r are graph-construction
constants, not free parameters of the Ncut criterion itself — the paper
fixes them per application rather than tuning them per image, and
:func:`~petrou.thresholding.bi_level.find_ncut_threshold` follows suit
with no co-optimization strategy for them.
"""

from __future__ import annotations

import numpy as np

__all__ = ["ncut_edges", "ncut_weight_matrix", "ncut_criterion"]


def ncut_edges(img_region: np.ndarray, r: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Find every unordered pixel pair within spatial radius ``r``.

    Each offset is visited once per pair — a forward half-neighbourhood
    (``dy > 0``, or ``dy == 0`` and ``dx > 0``) — so no edge is double
    counted. Independent of the edge-weight parameters, so it can be
    computed once per image and reused across several ``d_I``/``d_X``
    tried by hand via :func:`ncut_weight_matrix`.

    Parameters
    ----------
    img_region : np.ndarray, shape (H, W)
        Grayscale pixel array, values expected in ``[0, 255]``.
    r : int
        Neighbourhood radius. Two pixels are connected iff
        ``dx**2 + dy**2 < r**2`` (paper's eq. 7 condition). Default 2.

    Returns
    -------
    gray_i, gray_j : np.ndarray, shape (E,)
        Gray levels of both endpoints, for every edge.
    dist_sq : np.ndarray, shape (E,)
        Squared spatial distance, for every edge.
    """
    offsets = [
        (dy, dx)
        for dy in range(r)
        for dx in range(-r + 1, r)
        if (dy > 0 or dx > 0) and dx * dx + dy * dy < r * r
    ]

    img = img_region.astype(np.int32)
    h, w = img.shape

    gi_parts, gj_parts, d2_parts = [], [], []
    for dy, dx in offsets:
        y0, y1 = max(0, -dy), h - max(0, dy)
        x0, x1 = max(0, -dx), w - max(0, dx)
        if y0 >= y1 or x0 >= x1:
            continue
        a = img[y0:y1, x0:x1].ravel()
        gi_parts.append(a)
        gj_parts.append(img[y0 + dy : y1 + dy, x0 + dx : x1 + dx].ravel())
        d2_parts.append(np.full(a.size, float(dy * dy + dx * dx)))

    if not gi_parts:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int32), np.empty(0, dtype=np.float64)

    return np.concatenate(gi_parts), np.concatenate(gj_parts), np.concatenate(d2_parts)


def ncut_weight_matrix(
    gray_i: np.ndarray,
    gray_j: np.ndarray,
    dist_sq: np.ndarray,
    d_i: float = 625.0,
    d_x: float = 4.0,
) -> np.ndarray:
    """
    Bin precomputed edges into the 256x256 gray-level cut matrix M.

    Parameters
    ----------
    gray_i, gray_j, dist_sq : np.ndarray
        Output of :func:`ncut_edges`.
    d_i : float
        Intensity-difference sensitivity (paper's ``d_I``). Default 625,
        the value used throughout the paper's experiments.
    d_x : float
        Spatial-distance sensitivity (paper's ``d_X``). Default 4.

    Returns
    -------
    np.ndarray, shape (256, 256)
        Symmetric: ``M[i, j] == M[j, i]``.
    """
    weights = np.exp(-((gray_i - gray_j) ** 2) / d_i - dist_sq / d_x)
    flat = np.bincount(gray_i * 256 + gray_j, weights=weights, minlength=256 * 256)
    flat = flat + np.bincount(gray_j * 256 + gray_i, weights=weights, minlength=256 * 256)
    return flat.reshape(256, 256)


def ncut_criterion(M: np.ndarray, t: int | None = None) -> float | np.ndarray:
    """
    Normalized-cut criterion from the weight matrix M (paper's eq. 13).

    Splits gray levels at ``t`` into A = {0..t}, B = {t+1..255}. Every
    quantity Ncut needs reduces to row sums and a 2-D cumulative sum of M,
    so every ``t`` is evaluated in one O(256^2) vectorised pass — the same
    style as ``otsu_criterion``'s O(256) scan, once M is built:

        asso(A,A) = M[:t+1, :t+1].sum()           -- diagonal of the 2-D cumsum
        row_total(t) = M[:t+1, :].sum()            -- cumsum of M's row sums
        cut(A,B)  = row_total(t) - asso(A,A)
        asso(B,B) = M.sum() - row_total(t) - cut(A,B)

    Returns the *negative* Ncut so "higher = better" holds here too, even
    though the paper searches for the minimum.

    Parameters
    ----------
    M : np.ndarray, shape (256, 256)
        From :func:`ncut_weight_matrix`.
    t : int or None
        * ``None`` — return an ``np.ndarray`` of shape ``(256,)`` with the
          score for every threshold. ``t=255`` (B would be empty) always
          gets the worst score, -2.0.
        * ``int``  — return the scalar score for threshold ``t``.

    Returns
    -------
    float or np.ndarray
        Higher value = better threshold, matching every other criterion
        in :mod:`petrou.objectives`.
    """
    row_sum = M.sum(axis=1)
    total = float(row_sum.sum())

    if total == 0.0:
        return np.full(256, -2.0) if t is None else -2.0

    asso_AA = np.diagonal(np.cumsum(np.cumsum(M, axis=0), axis=1))
    row_cum = np.cumsum(row_sum)
    cut_AB = row_cum - asso_AA
    asso_BB = total - row_cum - cut_AB

    denom_A, denom_B = asso_AA + cut_AB, asso_BB + cut_AB
    # A or B empty <=> t below the first / at-or-above the last grey level that has edges. Decided on
    # the occupied rows, not on the denominators, which carry ~1e-13 subtraction residue when empty.
    occupied = np.flatnonzero(row_sum > 0)
    ts = np.arange(256)
    valid = (ts >= occupied[0]) & (ts < occupied[-1]) & (denom_A > 0) & (denom_B > 0)

    ncut = np.full(256, 2.0)
    ncut[valid] = cut_AB[valid] / denom_A[valid] + cut_AB[valid] / denom_B[valid]

    scores = -ncut
    return scores if t is None else float(scores[t])
