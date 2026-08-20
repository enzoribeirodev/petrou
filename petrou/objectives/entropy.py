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
    p = hist.astype(np.float64) / hist.sum()
    cumsum = np.cumsum(p)
    PA, PB = float(cumsum[t]), 1.0 - float(cumsum[t])

    if PA == 0.0 or PB == 0.0:
        return 0.0, 0.0

    pA = p[: t + 1] / PA
    pB = p[t + 1 :] / PB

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

    p = hist.astype(np.float64) / hist.sum()
    cumsum = np.cumsum(p)
    PA, PB = float(cumsum[t]), 1.0 - float(cumsum[t])

    if PA == 0.0 or PB == 0.0:
        return 0.0, 0.0

    pA = p[: t + 1] / PA
    pB = p[t + 1 :] / PB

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

    p = hist.astype(np.float64) / hist.sum()
    cumsum = np.cumsum(p)
    PA, PB = float(cumsum[t]), 1.0 - float(cumsum[t])

    if PA == 0.0 or PB == 0.0:
        return 0.0, 0.0

    pA = p[: t + 1] / PA
    pB = p[t + 1 :] / PB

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


def masi_r_adaptive(hist: np.ndarray, img_region: np.ndarray) -> float:
    """
    Estimate the MASI ``r`` parameter adaptively.

    Heuristic: ``r = argmax(hist) / max(pixel_value)``.  This positions
    ``r`` relative to the dominant intensity mode of the image.

    Parameters
    ----------
    hist : np.ndarray, shape (256,)
        Pre-computed histogram.
    img_region : np.ndarray
        Pixel array (any shape, grayscale).

    Returns
    -------
    float in (0, 1]
    """
    f_max = int(img_region.max())
    return int(hist.argmax()) / f_max if f_max > 0 else 1.0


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

    p = hist.astype(np.float64) / hist.sum()
    cumsum = np.cumsum(p)
    PA, PB = float(cumsum[t]), 1.0 - float(cumsum[t])

    if PA == 0.0 or PB == 0.0:
        return 0.0, 0.0

    pA = p[: t + 1] / PA
    pB = p[t + 1 :] / PB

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

    p = hist.astype(np.float64) / hist.sum()
    cumsum = np.cumsum(p)
    PA, PB = float(cumsum[t]), 1.0 - float(cumsum[t])

    if PA == 0.0 or PB == 0.0:
        return 0.0, 0.0, 0.0, 0.0

    pA = p[: t + 1] / PA
    pB = p[t + 1 :] / PB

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
    Kaniadakis (kappa) entropy criterion for bi-level thresholding (Lei & Fan, 2019).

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
