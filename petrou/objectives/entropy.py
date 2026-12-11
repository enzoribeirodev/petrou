"""
petrou.objectives.entropy
==========================
Entropy-based thresholding objective functions: Shannon, Tsallis, MASI,
Renyi, and Kaniadakis.

All functions accept a pre-computed histogram as their first argument so
that the caller owns when the histogram is computed.  This avoids repeating
``np.histogram`` inside every optimizer iteration.

Convention: higher score = better threshold for all functions here.
"""

from __future__ import annotations

from typing import Any

import numpy as np

__all__ = [
    "shannon_entropy",
    "tsallis_entropy",
    "tsallis_q_automatic",
    "masi_entropy",
    "masi_r_adaptive",
    "long_range_correlation_shannon_masi",
    "long_range_correlation_shannon_tsallis",
    "renyi_entropy",
    "kaniadakis_entropy",
]


def _split(hist: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray] | None:
    """
    Class-conditional distributions ``(pA, pB)`` for A = levels ≤ t, B = levels > t, or ``None``
    when either class is empty.

    Emptiness is decided on the integer pixel *counts*, which sum exactly. The earlier
    ``PB = 1 - cumsum(p)[t]`` is ~1e-16 rather than 0 at the brightest occupied level, which let
    an empty class through the ``PB == 0`` guard: Tsallis then scored the empty side as
    ``1/(q-1)`` (its maximum, e.g. 2.5 at q=1.4) and that degenerate split won the search.
    """
    counts = np.asarray(hist, dtype=np.float64)
    n_a = float(counts[: t + 1].sum())
    n_b = float(counts[t + 1 :].sum())
    if n_a == 0.0 or n_b == 0.0:
        return None
    return counts[: t + 1] / n_a, counts[t + 1 :] / n_b


def _xlogx_sum(p_side: np.ndarray, add_log_noise: bool) -> float:
    """
    ``sum(p * log(p))`` over one side of a split, under the standard entropy
    convention ``0 * log(0) := 0``.

    Real histograms routinely have empty bins within an otherwise non-empty
    region (most gray levels are unused in any given side of a split), so
    masking those out is not an edge case to special-case — it is the normal
    path. Masking rather than nudging with ``eps`` also means ``log(0)`` is
    never evaluated at all, so this is silent by construction, not merely
    warning-free: the previous ``p * np.log(p + eps)`` with ``eps=0`` (i.e.
    ``add_log_noise=False``) computed ``0 * log(0) = 0 * -inf = nan`` in IEEE
    754 arithmetic and silently poisoned the score with NaN.
    """
    eps = 1e-12 if add_log_noise else 0.0
    nonzero = p_side > 0
    return float(np.sum(p_side[nonzero] * np.log(p_side[nonzero] + eps)))


def _shannon_entropy_parts(
    hist: np.ndarray,
    t: int,
    add_log_noise: bool = True,
) -> tuple[float, float]:
    """
    Background/foreground Shannon entropy, S^A(t) and S^B(t), computed
    separately rather than summed. Shared by :func:`shannon_entropy` (which
    sums them) and :func:`long_range_correlation_shannon_masi` (which needs them apart).
    """
    split = _split(hist, t)
    if split is None:
        return 0.0, 0.0
    pA, pB = split

    SA = -_xlogx_sum(pA, add_log_noise)
    SB = -_xlogx_sum(pB, add_log_noise)
    return SA, SB


def shannon_entropy(
    hist: np.ndarray,
    t: int,
    add_log_noise: bool = True,
) -> float:
    """
    Shannon entropy criterion for bi-level thresholding (Kapur et al., 1985).

    Splits the histogram at ``t`` into background (A, pixels ≤ t) and
    foreground (B, pixels > t) and sums their a priori entropies:

        H(t) = -sum(pA·ln(pA)) - sum(pB·ln(pB))

    This is the ``q → 1`` / ``r → 1`` limit shared by Tsallis and MASI
    entropy, and every other generalized entropy in this module.

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
        Absolute-frequency histogram of the image region.
    t : int
        Candidate threshold in ``[0, 255]``.
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0).  Default ``True``
        — without it, any zero-count bin makes ``pA_i * log(pA_i)`` evaluate
        to ``0 * -inf = NaN`` in IEEE 754 arithmetic instead of the
        mathematically correct limit of ``0``.

    Returns
    -------
    float
        Shannon entropy value — higher is better.
    """
    SA, SB = _shannon_entropy_parts(hist, t, add_log_noise)
    return SA + SB


def _tsallis_entropy_parts(
    hist: np.ndarray,
    q: float,
    t: int,
    add_log_noise: bool = False,
) -> tuple[float, float]:
    """
    Background/foreground Tsallis entropy, S_q(A) and S_q(B), computed
    separately rather than combined. Shared by :func:`tsallis_entropy`
    (which combines them non-additively) and available for building custom
    trade-off criteria the same way :func:`long_range_correlation_shannon_masi` combines
    Shannon and MASI parts.
    """
    if abs(q - 1.0) < 1e-9:          # Shannon limit
        return _shannon_entropy_parts(hist, t, add_log_noise)

    split = _split(hist, t)
    if split is None:
        return 0.0, 0.0
    pA, pB = split

    SA = (1.0 - float(np.sum(pA ** q))) / (q - 1.0)
    SB = (1.0 - float(np.sum(pB ** q))) / (q - 1.0)
    return SA, SB


def tsallis_entropy(
    hist: np.ndarray,
    q: float,
    t: int,
    add_log_noise: bool = False,
) -> float:
    """
    Tsallis non-extensive entropy criterion for bi-level thresholding.

    Splits the histogram at ``t`` into background (A, pixels ≤ t) and
    foreground (B, pixels > t) and computes the non-additive combination:

        S_q(A,B) = S_q(A) + S_q(B) + (1 − q)·S_q(A)·S_q(B)

    When ``q → 1`` the formula reduces to :func:`shannon_entropy` (Kapur).

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
        Absolute-frequency histogram of the image region.
    q : float
        Entropic index.  ``q = 1`` → Shannon.  Typical useful range: (0.01, 3.0).
    t : int
        Candidate threshold in ``[0, 255]``.
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0).  Recommended
        when jointly optimizing ``q`` over sparse histograms.

    Returns
    -------
    float
        Tsallis entropy value — higher is better.
    """
    SA, SB = _tsallis_entropy_parts(hist, q, t, add_log_noise)
    return SA + SB + (1.0 - q) * SA * SB


def tsallis_q_automatic(
    hist: np.ndarray,
    q_min: float = 0.01,
    q_max: float = 2.0,
    steps: int = 200,
) -> tuple[float, float]:
    """
    Estimate the optimal Tsallis ``q`` from the image histogram.

    Selects the ``q`` that minimises the ratio S_q / S_q_max, where S_q_max
    is the entropy of the uniform distribution.  A low ratio signals that the
    histogram is far from uniform (high contrast) — the regime where Tsallis
    is most discriminative.

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
    q_min, q_max : float
    steps : int
        Number of ``q`` values evaluated.

    Returns
    -------
    q_opt : float
    ratio_min : float
        Diagnostic value — the minimum S_q / S_q_max ratio found.
    """
    p = hist.astype(np.float64) / hist.sum()
    q_vals = np.linspace(q_min, q_max, steps)
    ratios = np.empty(steps)

    for i, q in enumerate(q_vals):
        if abs(q - 1.0) < 1e-9:
            Sq = float(-np.sum(p * np.log(p + 1e-12)))
            Sm = float(np.log(256))
        else:
            Sq = float((1.0 - np.sum(p ** q)) / (q - 1.0))
            Sm = float((1.0 - 256 ** (1.0 - q)) / (q - 1.0))
        ratios[i] = Sq / Sm if Sm != 0 else 1.0

    idx = int(np.argmin(ratios))
    return float(q_vals[idx]), float(ratios[idx])


def _masi_entropy_parts(
    hist: np.ndarray,
    r: float,
    t: int,
    add_log_noise: bool = True,
    verbose: bool = False,
) -> tuple[float, float]:
    """
    Background/foreground MASI entropy, S^A_r(t) and S^B_r(t), computed
    separately rather than summed. Shared by :func:`masi_entropy` (which
    sums them) and :func:`long_range_correlation_shannon_masi` (which needs them apart).
    """
    if abs(r - 1.0) < 1e-9:          # Shannon limit
        return _shannon_entropy_parts(hist, t, add_log_noise)

    split = _split(hist, t)
    if split is None:
        return 0.0, 0.0
    pA, pB = split

    EA = _xlogx_sum(pA, add_log_noise)
    EB = _xlogx_sum(pB, add_log_noise)
    argA = 1.0 - (1.0 - r) * EA
    argB = 1.0 - (1.0 - r) * EB

    if argA <= 0.0 or argB <= 0.0:
        if verbose:
            import warnings
            warnings.warn(
                f"masi_entropy: log argument ≤ 0 for r={r:.4f}. "
                "r may be too large for this image.",
                RuntimeWarning, stacklevel=2,
            )
        return 0.0, 0.0

    SA = float(np.log(argA) / (1.0 - r))
    SB = float(np.log(argB) / (1.0 - r))
    return SA, SB


def masi_entropy(
    hist: np.ndarray,
    r: float,
    t: int,
    add_log_noise: bool = True,
    verbose: bool = False,
) -> float:
    """
    Modified Arimoto–Shepp–Information (MASI) entropy criterion.

    When ``r = 1`` the formula reduces to :func:`shannon_entropy`.

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
    r : float
        Shape parameter.  ``r = 1`` → Shannon.  Typical range: (0.01, 3.0).
    t : int
        Candidate threshold.
    add_log_noise : bool
        Stabilise log(0) with ε = 1e-12.  Default ``True`` — MASI is more
        sensitive to log(0) than Tsallis.
    verbose : bool
        Emit a ``RuntimeWarning`` when the log argument is non-positive
        (``r`` too large for this image's entropy range).

    Returns
    -------
    float
        MASI entropy value — higher is better.
    """
    SA, SB = _masi_entropy_parts(hist, r, t, add_log_noise, verbose)
    return SA + SB


def masi_r_adaptive(hist: np.ndarray, img_region: np.ndarray | None = None) -> float:
    """
    Adaptive MASI ``r`` (Lei, Li, Wang & Yu, "An efficient adaptive Masi entropy multilevel
    thresholding algorithm based on dynamic programming", J. Vis. Commun. Image Represent. 98, 2024).

        r = i_max / f_max,   i_max = argmax_i p_i,   f_max = max{i | p_i > 0}

    i.e. the most frequent grey level over the brightest occupied one. As analysed by Hegazy &
    Gabr ("Enhancing Image Thresholding with Masi Entropy: An Empirical Approach to Parameter
    Selection", WSCG 2025, §3), ``r`` then lies in ``[0, 1]``, but MASI is not computable at
    ``r = 0`` or ``r = 1`` and the ratio is undefined when ``f_max = 0``; in those cases the method
    falls back to the literature value ``r = 1.2``.

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
        Pre-computed histogram. ``f_max`` is read from it (the brightest *occupied* bin).
    img_region : np.ndarray, optional
        Unused; kept for backward compatibility with petrou ≤ 0.1.3.

    Returns
    -------
    float in ``(0, 1)``, or ``1.2`` in the degenerate cases above.
    """
    occupied = np.flatnonzero(hist)
    if occupied.size == 0:
        return _MASI_R_FALLBACK
    i_max, f_max = int(np.argmax(hist)), int(occupied[-1])
    if f_max == 0 or i_max == 0 or i_max == f_max:
        return _MASI_R_FALLBACK
    return i_max / f_max


_MASI_R_FALLBACK = 1.2


def long_range_correlation_shannon_masi(
    hist: np.ndarray,
    r: float,
    t: int,
    masi_side: str = "foreground",
    add_log_noise: bool = True,
) -> float:
    """
    Masi–Shannon long-range-correlation trade-off criterion
    (Ferreira Júnior, Mello, Ribeiro & Giraldi, 2025).

    Shannon entropy models short-range pixel correlation; MASI entropy
    (parametrised by ``r``) captures long-range correlation. Rather than
    summing both sides of the split with the same entropy (as
    :func:`shannon_entropy` / :func:`masi_entropy` do), this criterion puts
    Shannon on one side and MASI on the other, and takes the *minimum* of
    the two — a max–min trade-off in the spirit of Lin & Ou's Tsallis–Shannon
    criterion, with MASI in place of Tsallis:

        F(t) = min(S^A(t), S^B_r(t))    if masi_side == "foreground"  (paper's eq. 12)
        F(t) = min(S^A_r(t), S^B(t))    if masi_side == "background"  (paper's eq. 13)

    where S^A/S^B are Shannon entropy and S^A_r/S^B_r are MASI entropy of
    order ``r``, each restricted to one side of the split (A = background,
    pixels ≤ t; B = foreground, pixels > t).

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
        Absolute-frequency histogram of the image region.
    r : float
        MASI entropic order applied to the ``masi_side`` region.
    t : int
        Candidate threshold in ``[0, 255]``.
    masi_side : {"foreground", "background"}
        Which side of the split gets MASI entropy (long-range) instead of
        Shannon (short-range). ``"foreground"`` is the paper's primary
        proposal; the paper falls back to ``"background"`` when the
        foreground variant doesn't reach a good match for a given image —
        there is no rule for which side is right ahead of time, so both are
        worth trying (see :func:`~petrou.metrics.uniformity.uniformity_measure`
        for an unsupervised way to compare the resulting segmentations).
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0).

    Returns
    -------
    float
        min(.,.) of the two entropy sides — higher is better, like every
        other criterion here. 0 when either side has no probability mass.
    """
    SA_shannon, SB_shannon = _shannon_entropy_parts(hist, t, add_log_noise)
    SA_masi, SB_masi = _masi_entropy_parts(hist, r, t, add_log_noise)

    if masi_side == "background":
        a, b = SA_masi, SB_shannon
    else:
        a, b = SA_shannon, SB_masi

    if a == 0.0 or b == 0.0:
        return 0.0
    return min(a, b)


class _ClassTable:
    """
    Per-threshold class statistics of one histogram, for scoring *every* ``t`` at once.

    Solving ``t_opt(p) = argmax_t F(t, p)`` for many values of an entropic index ``p`` (as the
    ``"anneal"`` / ``"quality"`` strategies of the bi-level finders do) would cost 256 scalar
    evaluations per ``p``. Every criterion here depends on ``t`` only through per-class sums —
    ``sum p log p`` (independent of the index, tabulated once) and ``sum p**x`` (one cumulative
    sum per ``x``) — so :func:`_all_t_scores` evaluates all 256 thresholds in O(256).

    ``sum p log p`` uses the same code as the scalar functions, so Shannon / MASI terms agree to
    the last ulp (NumPy's vectorised ``log`` may round differently from the scalar one). Power
    sums are computed as cumulative ``sum(h**x) / n**x`` from each end of the histogram and agree
    with the scalar ``sum((h/n)**x)`` to rounding.
    """

    def __init__(self, hist: np.ndarray):
        self.hist = np.asarray(hist, dtype=np.float64)
        self.n_a = np.cumsum(self.hist)
        self.n_b = self.n_a[-1] - self.n_a
        self.valid = (self.n_a > 0) & (self.n_b > 0)
        self._xlogx: dict[bool, tuple[np.ndarray, np.ndarray]] = {}

    def xlogx(self, add_log_noise: bool) -> tuple[np.ndarray, np.ndarray]:
        """``(E_A(t), E_B(t))`` with ``E = sum p log p`` of each class (0 where invalid)."""
        if add_log_noise not in self._xlogx:
            e_a, e_b = np.zeros(256), np.zeros(256)
            for t in np.flatnonzero(self.valid):
                pA, pB = _split(self.hist, int(t))
                e_a[t] = _xlogx_sum(pA, add_log_noise)
                e_b[t] = _xlogx_sum(pB, add_log_noise)
            self._xlogx[add_log_noise] = (e_a, e_b)
        return self._xlogx[add_log_noise]

    def power_sums(self, x: float) -> tuple[np.ndarray, np.ndarray]:
        """``(sum pA**x, sum pB**x)`` for every ``t`` (0 where invalid)."""
        hx = self.hist ** x
        cum_a = np.cumsum(hx)
        # Class B summed from the bright end, not as total - cum_a: no cancellation for small tails.
        cum_b = np.zeros(256)
        cum_b[:-1] = np.cumsum(hx[::-1])[::-1][1:]
        out_a, out_b = np.zeros(256), np.zeros(256)
        v = self.valid
        out_a[v] = cum_a[v] / self.n_a[v] ** x
        out_b[v] = cum_b[v] / self.n_b[v] ** x
        return out_a, out_b

    # -- per-class parts, vectorised mirrors of the scalar ``_*_parts`` helpers

    def shannon(self, add_log_noise: bool) -> tuple[np.ndarray, np.ndarray]:
        e_a, e_b = self.xlogx(add_log_noise)
        return -e_a, -e_b

    def tsallis(self, q: float, add_log_noise: bool) -> tuple[np.ndarray, np.ndarray]:
        if abs(q - 1.0) < 1e-9:
            return self.shannon(add_log_noise)
        s_a, s_b = self.power_sums(q)
        v = self.valid
        return np.where(v, (1.0 - s_a) / (q - 1.0), 0.0), np.where(v, (1.0 - s_b) / (q - 1.0), 0.0)

    def masi(self, r: float, add_log_noise: bool) -> tuple[np.ndarray, np.ndarray]:
        if abs(r - 1.0) < 1e-9:
            return self.shannon(add_log_noise)
        e_a, e_b = self.xlogx(add_log_noise)
        arg_a, arg_b = 1.0 - (1.0 - r) * e_a, 1.0 - (1.0 - r) * e_b
        ok = self.valid & (arg_a > 0.0) & (arg_b > 0.0)
        out_a, out_b = np.zeros(256), np.zeros(256)
        out_a[ok] = np.log(arg_a[ok]) / (1.0 - r)
        out_b[ok] = np.log(arg_b[ok]) / (1.0 - r)
        return out_a, out_b

    def renyi(self, alpha: float, add_log_noise: bool) -> tuple[np.ndarray, np.ndarray]:
        if abs(alpha - 1.0) < 1e-9:
            return self.shannon(add_log_noise)
        eps = 1e-12 if add_log_noise else 0.0
        s_a, s_b = self.power_sums(alpha)
        v = self.valid
        out_a, out_b = np.zeros(256), np.zeros(256)
        out_a[v] = np.log(s_a[v] + eps) / (1.0 - alpha)
        out_b[v] = np.log(s_b[v] + eps) / (1.0 - alpha)
        return out_a, out_b

    def kaniadakis(self, kappa: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        if abs(kappa) < 1e-9:
            s_a, s_b = self.shannon(True)
            return s_a, s_b, np.ones(256), np.ones(256)
        pos_a, pos_b = self.power_sums(1.0 + kappa)
        neg_a, neg_b = self.power_sums(1.0 - kappa)
        return (-(pos_a - neg_a) / (2.0 * kappa), -(pos_b - neg_b) / (2.0 * kappa),
                (pos_a + neg_a) / 2.0, (pos_b + neg_b) / 2.0)


def _min_rule(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Vectorised ``0 if a == 0 or b == 0 else min(a, b)`` of the long-range criteria."""
    return np.where((a != 0.0) & (b != 0.0), np.minimum(a, b), 0.0)


def _all_t_scores(criterion: str, table: _ClassTable, p: float, **kw: Any) -> np.ndarray:
    """
    Score of every threshold ``t`` in ``[0, 255]`` for ``criterion`` at index ``p``; entry ``t``
    matches the scalar function (``tsallis_entropy(hist, p, t, ...)`` etc.).

    ``kw``: ``add_log_noise`` (all but kaniadakis), ``side`` (long-range criteria).
    """
    noise = kw.get("add_log_noise", False)
    if criterion == "tsallis":
        a, b = table.tsallis(p, noise)
        return a + b + (1.0 - p) * a * b
    if criterion == "masi":
        a, b = table.masi(p, noise)
        return a + b
    if criterion == "renyi":
        a, b = table.renyi(p, noise)
        return a + b
    if criterion == "kaniadakis":
        s_a, s_b, k_a, k_b = table.kaniadakis(p)
        return s_a * k_b + s_b * k_a
    if criterion in ("long_range_masi", "long_range_tsallis"):
        sh_a, sh_b = table.shannon(noise)
        lr_a, lr_b = (table.masi if criterion == "long_range_masi" else table.tsallis)(p, noise)
        if kw.get("side", "foreground") == "background":
            return _min_rule(lr_a, sh_b)
        return _min_rule(sh_a, lr_b)
    raise ValueError(f"Unknown criterion {criterion!r}.")


def long_range_correlation_shannon_tsallis(
    hist: np.ndarray,
    q: float,
    t: int,
    tsallis_side: str = "foreground",
    add_log_noise: bool = False,
) -> float:
    """
    Tsallis–Shannon long-range-correlation trade-off criterion (Lin & Ou).

    Same short-range/long-range max–min trade-off family as
    :func:`long_range_correlation_shannon_masi`, with Tsallis entropy of
    order ``q`` standing in for MASI as the long-range side:

        F(t) = min(S^A(t), S^B_q(t))    if tsallis_side == "foreground"
        F(t) = min(S^A_q(t), S^B(t))    if tsallis_side == "background"

    where S^A/S^B are Shannon entropy and S^A_q/S^B_q are Tsallis entropy
    of order ``q``, each restricted to one side of the split (A =
    background, pixels ≤ t; B = foreground, pixels > t).

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
        Absolute-frequency histogram of the image region.
    q : float
        Tsallis entropic order applied to the ``tsallis_side`` region.
    t : int
        Candidate threshold in ``[0, 255]``.
    tsallis_side : {"foreground", "background"}
        Which side of the split gets Tsallis entropy instead of Shannon.
        No rule favours one side ahead of time — compare both the same way
        as :func:`long_range_correlation_shannon_masi`'s ``masi_side``,
        e.g. with :func:`~petrou.metrics.uniformity.uniformity_measure`.
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0). Default
        ``False``, matching :func:`tsallis_entropy` — Tsallis only takes a
        log at the Shannon limit (``q ≈ 1``).

    Returns
    -------
    float
        min(.,.) of the two entropy sides — higher is better, like every
        other criterion here. 0 when either side has no probability mass.
    """
    SA_shannon, SB_shannon = _shannon_entropy_parts(hist, t, add_log_noise)
    SA_tsallis, SB_tsallis = _tsallis_entropy_parts(hist, q, t, add_log_noise)

    if tsallis_side == "background":
        a, b = SA_tsallis, SB_shannon
    else:
        a, b = SA_shannon, SB_tsallis

    if a == 0.0 or b == 0.0:
        return 0.0
    return min(a, b)


def _renyi_entropy_parts(
    hist: np.ndarray,
    alpha: float,
    t: int,
    add_log_noise: bool = True,
) -> tuple[float, float]:
    """
    Background/foreground Renyi entropy, H_A^alpha(t) and H_B^alpha(t),
    computed separately rather than summed. Shared by :func:`renyi_entropy`
    (which sums them) and available for building custom trade-off criteria
    the same way :func:`long_range_correlation_shannon_masi` combines Shannon and MASI
    parts.
    """
    if abs(alpha - 1.0) < 1e-9:      # Shannon limit
        return _shannon_entropy_parts(hist, t, add_log_noise)

    split = _split(hist, t)
    if split is None:
        return 0.0, 0.0
    pA, pB = split

    eps = 1e-12 if add_log_noise else 0.0
    HA = float(np.log(float(np.sum(pA ** alpha)) + eps) / (1.0 - alpha))
    HB = float(np.log(float(np.sum(pB ** alpha)) + eps) / (1.0 - alpha))
    return HA, HB


def renyi_entropy(
    hist: np.ndarray,
    alpha: float,
    t: int,
    add_log_noise: bool = True,
) -> float:
    """
    Renyi entropy criterion for bi-level thresholding (Sahoo, Wilkins & Yeager, 1997).

    Splits the histogram at ``t`` into background (A, pixels ≤ t) and
    foreground (B, pixels > t) and sums their a priori Renyi entropies of
    order ``alpha``:

        H_A^alpha(t) = ln(sum(pA**alpha)) / (1 − alpha)
        H_B^alpha(t) = ln(sum(pB**alpha)) / (1 − alpha)

    When ``alpha → 1`` the formula reduces to :func:`shannon_entropy`.

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
        Absolute-frequency histogram of the image region.
    alpha : float
        Entropic order.  ``alpha = 1`` → Shannon.  Sahoo et al. observe three
        distinct threshold regimes depending on whether ``0 < alpha < 1`` or
        ``alpha > 1``.
    t : int
        Candidate threshold in ``[0, 255]``.
    add_log_noise : bool
        Add ε = 1e-12 inside logarithms to prevent log(0).  Default ``True``
        — unlike Tsallis, Renyi takes a log at every ``alpha`` (not just the
        Shannon limit), so ``sum(pX**alpha)`` underflowing to 0 is more
        likely, similar to MASI.

    Returns
    -------
    float
        Renyi entropy value — higher is better.
    """
    HA, HB = _renyi_entropy_parts(hist, alpha, t, add_log_noise)
    return HA + HB


def _kaniadakis_entropy_parts(
    hist: np.ndarray,
    kappa: float,
    t: int,
) -> tuple[float, float, float, float]:
    """
    Background/foreground Kaniadakis entropies ``S`` and normalizers ``K``,
    (S_A, S_B, K_A, K_B), computed separately rather than combined. Shared by
    :func:`kaniadakis_entropy` (which combines them as
    ``S_A·K_B + S_B·K_A``) and available for building custom trade-off
    criteria the same way :func:`long_range_correlation_shannon_masi` combines Shannon
    and MASI parts. Unlike the other ``_parts`` helpers here, both ``S`` and
    ``K`` are needed — the two-region kappa-entropy isn't additive in ``S``
    alone.
    """
    if abs(kappa) < 1e-9:            # Shannon limit
        SA, SB = _shannon_entropy_parts(hist, t)
        return SA, SB, 1.0, 1.0

    split = _split(hist, t)
    if split is None:
        return 0.0, 0.0, 0.0, 0.0
    pA, pB = split

    pA_pos, pA_neg = pA ** (1.0 + kappa), pA ** (1.0 - kappa)
    pB_pos, pB_neg = pB ** (1.0 + kappa), pB ** (1.0 - kappa)

    S_A = -float(np.sum(pA_pos - pA_neg)) / (2.0 * kappa)
    S_B = -float(np.sum(pB_pos - pB_neg)) / (2.0 * kappa)
    K_A = float(np.sum(pA_pos + pA_neg)) / 2.0
    K_B = float(np.sum(pB_pos + pB_neg)) / 2.0
    return S_A, S_B, K_A, K_B


def kaniadakis_entropy(
    hist: np.ndarray,
    kappa: float,
    t: int,
) -> float:
    """
    Kaniadakis (kappa) entropy criterion for bi-level thresholding (Lei & Fan, Soft Computing, 2020).

    Splits the histogram at ``t`` into background (A, pixels ≤ t) and
    foreground (B, pixels > t) and combines their kappa-entropies ``S`` with
    their kappa-normalizers ``K``:

        S_kappa(t) = S_A(t)·K_B(t) + S_B(t)·K_A(t)

    where, for X in {A, B}:

        S_X(t) = -sum(pX**(1+kappa) − pX**(1−kappa)) / (2·kappa)
        K_X(t) =  sum(pX**(1+kappa) + pX**(1−kappa)) / 2

    When ``kappa → 0`` the formula reduces to :func:`shannon_entropy` — no
    log-stabilising ``eps`` is needed here since Kaniadakis entropy is
    purely power-based.

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
        Absolute-frequency histogram of the image region.
    kappa : float
        Kaniadakis index, ``0 < kappa < 1``.  ``kappa → 0`` → Shannon.
    t : int
        Candidate threshold in ``[0, 255]``.

    Returns
    -------
    float
        Kaniadakis entropy value — higher is better.
    """
    S_A, S_B, K_A, K_B = _kaniadakis_entropy_parts(hist, kappa, t)
    return S_A * K_B + S_B * K_A
