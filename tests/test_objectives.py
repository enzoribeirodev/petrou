"""Objective functions: limits, consistency between modes, and paper fidelity."""

from __future__ import annotations

import numpy as np
import pytest

import petrou as P

TS = range(1, 255)


# --------------------------------------------------------------------------- Otsu

def test_otsu_vectorised_matches_scalar(bimodal_hist):
    vec = P.otsu_criterion(bimodal_hist)
    scalar = np.array([P.otsu_criterion(bimodal_hist, t) for t in range(255)])
    np.testing.assert_allclose(vec[:255], scalar, rtol=1e-6, atol=1e-6)


def test_otsu_empty_histogram():
    assert np.all(P.otsu_criterion(np.zeros(256)) == 0)
    assert P.otsu_criterion(np.zeros(256), 10) == 0.0


def test_otsu_modes_exactly_equal_as_documented(bimodal_hist):
    vec = P.otsu_criterion(bimodal_hist)
    assert all(vec[t] == P.otsu_criterion(bimodal_hist, t) for t in range(255))


def test_otsu_vectorised_non_negative():
    hist = np.zeros(256)
    hist[10], hist[100] = 5, 7
    assert np.all(P.otsu_criterion(hist) >= 0)


# --------------------------------------------------------------------------- empty classes (regression)

@pytest.mark.parametrize(
    "fn",
    [
        lambda h, t: P.tsallis_entropy(h, 1.4, t),
        lambda h, t: P.tsallis_entropy(h, 1.01, t),
        lambda h, t: P.masi_entropy(h, 0.7, t),
        lambda h, t: P.renyi_entropy(h, 0.7, t),
        lambda h, t: P.kaniadakis_entropy(h, 0.8, t),
        lambda h, t: P.shannon_entropy(h, t),
        lambda h, t: P.otsu_criterion(h, t),
    ],
)
def test_split_at_or_past_last_occupied_level_scores_zero(fn, bimodal_hist):
    """1 - cumsum(p) is ~1e-16 (not 0) here; the empty class used to score 1/(q-1) = 2.5 at q=1.4."""
    last = int(np.flatnonzero(bimodal_hist)[-1])
    for t in range(last, 256):
        assert fn(bimodal_hist, t) == 0.0


def test_ncut_never_scores_an_empty_class(square_img):
    gi, gj, d2 = P.ncut_edges(square_img, r=2)
    scores = P.ncut_criterion(P.ncut_weight_matrix(gi, gj, d2))
    assert np.all(scores <= 0)
    assert np.all(scores[200:] == -2.0) and np.all(scores[:50] == -2.0)


# --------------------------------------------------------------------------- Shannon limits

@pytest.mark.parametrize(
    "fn",
    [
        lambda h, t: P.tsallis_entropy(h, 1.0, t, add_log_noise=True),
        lambda h, t: P.masi_entropy(h, 1.0, t),
        lambda h, t: P.renyi_entropy(h, 1.0, t),
        lambda h, t: P.kaniadakis_entropy(h, 0.0, t),
    ],
    ids=["tsallis q=1", "masi r=1", "renyi a=1", "kaniadakis k=0"],
)
def test_generalised_entropies_reduce_to_shannon(bimodal_hist, fn):
    for t in (60, 120, 200):
        assert fn(bimodal_hist, t) == pytest.approx(P.shannon_entropy(bimodal_hist, t), rel=1e-9)


@pytest.mark.parametrize(
    ("fn", "param"),
    [(P.tsallis_entropy, 1.0), (P.masi_entropy, 1.0), (P.renyi_entropy, 1.0)],
)
def test_limit_is_continuous(bimodal_hist, fn, param):
    """Approaching the Shannon limit from both sides converges to the limit value."""
    at = fn(bimodal_hist, param, 120)
    assert fn(bimodal_hist, param + 1e-6, 120) == pytest.approx(at, rel=1e-4)
    assert fn(bimodal_hist, param - 1e-6, 120) == pytest.approx(at, rel=1e-4)


def test_kaniadakis_small_kappa_close_to_shannon(bimodal_hist):
    assert P.kaniadakis_entropy(bimodal_hist, 1e-4, 120) == pytest.approx(
        P.shannon_entropy(bimodal_hist, 120), rel=1e-3
    )


# --------------------------------------------------------------------------- numerical hygiene

@pytest.mark.parametrize(
    "fn",
    [
        lambda h, t: P.shannon_entropy(h, t, add_log_noise=False),
        lambda h, t: P.tsallis_entropy(h, 0.5, t),
        lambda h, t: P.tsallis_entropy(h, 2.5, t),
        lambda h, t: P.masi_entropy(h, 0.5, t, add_log_noise=False),
        lambda h, t: P.masi_entropy(h, 1.5, t, add_log_noise=False),
        lambda h, t: P.renyi_entropy(h, 0.5, t, add_log_noise=False),
        lambda h, t: P.kaniadakis_entropy(h, 0.8, t),
        lambda h, t: P.long_range_correlation_shannon_masi(h, 1.2, t),
        lambda h, t: P.long_range_correlation_shannon_tsallis(h, 0.8, t),
    ],
)
def test_no_nan_or_inf_on_sparse_histogram(fn, bimodal_img):
    hist, _ = np.histogram(bimodal_img // 4, bins=256, range=(0, 256))  # many empty bins
    vals = np.array([fn(hist, t) for t in range(256)])
    assert np.all(np.isfinite(vals))


@pytest.mark.parametrize("t", [0, 255])
def test_degenerate_split_scores_zero_for_entropies(t):
    hist = np.zeros(256)
    hist[100] = 10
    hist[150] = 10
    # t=255: background holds everything; t=0: foreground holds everything
    assert P.shannon_entropy(hist, t) == 0.0
    assert P.tsallis_entropy(hist, 0.7, t) == 0.0
    assert P.masi_entropy(hist, 0.7, t) == 0.0


# ----------------------------------------- tsallis_q_automatic (Rodrigues & Giraldi, SIBGRAPI 2009)

def test_q_automatic_grid_matches_paper(bimodal_hist):
    """Paper: 'For each q value in the range [0.01, 0.02, ..., 2.0]' — minimise S_q/S_max."""
    q, ratio = P.tsallis_q_automatic(bimodal_hist)
    assert 0.01 <= q <= 2.0
    assert round(q * 100) == pytest.approx(q * 100, abs=1e-9)  # on the 0.01 grid
    p = bimodal_hist / bimodal_hist.sum()
    grid = np.round(np.arange(1, 201) * 0.01, 2)
    ratios = [
        (1 - np.sum(p**g)) / (g - 1) / ((1 - 256 ** (1 - g)) / (g - 1)) if g != 1 else
        -np.sum(p[p > 0] * np.log(p[p > 0])) / np.log(256)
        for g in grid
    ]
    assert q == pytest.approx(grid[int(np.argmin(ratios))])
    assert ratio == pytest.approx(min(ratios), rel=1e-9)


# ----------------------------------------- masi_r_adaptive (Lei et al. 2024; Hegazy & Gabr, WSCG 2025)

def test_r_adaptive_is_imax_over_fmax(bimodal_img, bimodal_hist):
    expected = int(np.argmax(bimodal_hist)) / int(bimodal_img.max())
    assert P.masi_r_adaptive(bimodal_hist, bimodal_img) == pytest.approx(expected)


@pytest.mark.parametrize(
    "levels",
    [{0: 99, 200: 1}, {200: 99, 0: 1}, {0: 5}],
    ids=["imax=0 -> r=0", "imax=fmax -> r=1", "fmax=0 -> undefined"],
)
def test_r_adaptive_degenerate_falls_back_to_1_2(levels):
    """Hegazy & Gabr (WSCG 2025, §3): r = 0, r = 1 and f_max = 0 fall back to r = 1.2."""
    hist = np.zeros(256)
    for level, count in levels.items():
        hist[level] = count
    assert P.masi_r_adaptive(hist) == pytest.approx(1.2)


# --------------------------------------------------------------------------- long-range criteria = min of the two sides

def test_long_range_masi_is_min_of_sides(bimodal_hist):
    t, r = 120, 1.2
    from petrou.objectives.entropy import _masi_entropy_parts, _shannon_entropy_parts

    sa, sb = _shannon_entropy_parts(bimodal_hist, t)
    ma, mb = _masi_entropy_parts(bimodal_hist, r, t)
    assert P.long_range_correlation_shannon_masi(bimodal_hist, r, t) == pytest.approx(min(sa, mb))
    assert P.long_range_correlation_shannon_masi(bimodal_hist, r, t, masi_side="background") == pytest.approx(
        min(ma, sb)
    )


def test_long_range_tsallis_is_lin_ou_eq16(bimodal_hist):
    """Lin & Ou (2012), as restated by Nie et al. (2017, Eq. 16): max_t min(E(C0), E_q^T(C1))."""
    from petrou.objectives.entropy import _shannon_entropy_parts, _tsallis_entropy_parts

    t, q = 120, 0.8
    sa, _ = _shannon_entropy_parts(bimodal_hist, t, add_log_noise=False)
    _, tb = _tsallis_entropy_parts(bimodal_hist, q, t)
    assert P.long_range_correlation_shannon_tsallis(bimodal_hist, q, t) == pytest.approx(min(sa, tb))


# --------------------------------------------------------------------------- Ncut

def test_ncut_matrix_symmetric_and_modes_consistent(square_img):
    gi, gj, d2 = P.ncut_edges(square_img, r=2)
    M = P.ncut_weight_matrix(gi, gj, d2)
    np.testing.assert_allclose(M, M.T)
    scores = P.ncut_criterion(M)
    assert scores.shape == (256,)
    assert scores[255] == -2.0
    for t in (49, 50, 120, 199):
        assert P.ncut_criterion(M, t) == pytest.approx(scores[t])


def test_ncut_radius_one_has_no_edges(square_img):
    gi, _, _ = P.ncut_edges(square_img, r=1)
    assert gi.size == 0
