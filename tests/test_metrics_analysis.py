"""Segmentation metrics, uniformity measure, Bresenham profile, and public API surface."""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import petrou as P

ALL_METRICS = [
    P.misclassification_error, P.false_positive_rate, P.false_negative_rate,
    P.jaccard_index, P.dice_coefficient, P.dice_loss,
]


def test_perfect_segmentation(square_img):
    seg = (square_img > 100).astype(np.uint8) * 255
    assert P.misclassification_error(seg, seg) == 0.0
    assert P.false_positive_rate(seg, seg) == 0.0
    assert P.false_negative_rate(seg, seg) == 0.0
    assert P.jaccard_index(seg, seg) == 1.0
    assert P.dice_coefficient(seg, seg) == 1.0
    assert P.dice_loss(seg, seg) == 0.0


def test_known_confusion_values():
    seg = np.array([1, 1, 0, 0, 1, 0, 0, 0])
    gt = np.array([1, 0, 1, 0, 1, 0, 0, 0])  # TP=2 FP=1 FN=1 TN=4
    assert P.jaccard_index(seg, gt) == pytest.approx(2 / 4)
    assert P.dice_coefficient(seg, gt) == pytest.approx(4 / 6)
    assert P.misclassification_error(seg, gt) == pytest.approx(2 / 8)
    assert P.false_positive_rate(seg, gt) == pytest.approx(1 / 5)
    assert P.false_negative_rate(seg, gt) == pytest.approx(1 / 3)


def test_polarity_detection_and_inversion(square_img):
    seg = (square_img > 100).astype(np.uint8)
    inverted_gt = 1 - seg
    assert P.detect_gt_polarity(seg, inverted_gt) is True
    assert P.detect_gt_polarity(seg, seg) is False
    assert P.jaccard_index(seg, inverted_gt, invert_gt=True) == 1.0


@pytest.mark.parametrize("metric", ALL_METRICS)
def test_shape_mismatch_raises(metric):
    with pytest.raises(ValueError):
        metric(np.zeros((2, 2)), np.zeros((3, 3)))


@pytest.mark.parametrize("metric", ALL_METRICS)
def test_metrics_are_bounded(metric, rng):
    a, b = rng.integers(0, 2, 500), rng.integers(0, 2, 500)
    assert 0.0 <= metric(a, b) <= 1.0


# --------------------------------------------------------------------------- uniformity measure

def test_uniformity_matches_paper_eq34(bimodal_img):
    """Ferreira Júnior et al. (Entropy 2025, Eq. 34): UM = 1 - 2(σ1²+σ2²) / (N·M·(Imax-Imin)²)."""
    t = 125
    a, b = bimodal_img[bimodal_img <= t], bimodal_img[bimodal_img > t]
    rng_sq = (float(bimodal_img.max()) - float(bimodal_img.min())) ** 2
    expected = 1 - 2 * (a.var() + b.var()) / (bimodal_img.size * rng_sq)
    assert P.uniformity_measure(bimodal_img, t) == pytest.approx(expected)


def test_uniformity_degenerate_cases():
    assert P.uniformity_measure(np.full((4, 4), 7), 3) == 1.0
    assert P.uniformity_measure(np.arange(16).reshape(4, 4), 255) <= 1.0


# --------------------------------------------------------------------------- Bresenham

def test_bresenham_horizontal_and_diagonal():
    img = np.arange(100, dtype=np.uint8).reshape(10, 10)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # cv2 may be absent
        vals, _, p1, p2 = P.line_profile_bresenham(img, (0, 2), (9, 2))
        assert vals == list(range(20, 30))
        assert (p1, p2) == ((0, 2), (9, 2))
        diag, *_ = P.line_profile_bresenham(img, (0, 0), (9, 9))
        assert diag == [i * 11 for i in range(10)]


def test_bresenham_random_endpoints_in_bounds():
    img = np.zeros((5, 7), np.uint8)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        for _ in range(20):
            _, _, (x1, y1), (x2, y2) = P.line_profile_bresenham(img)
            assert 0 <= x1 < 7 and 0 <= x2 < 7 and 0 <= y1 < 5 and 0 <= y2 < 5


def test_bresenham_requires_2d():
    with pytest.raises(ValueError):
        P.line_profile_bresenham(np.zeros((3, 3, 3)))


# --------------------------------------------------------------------------- public API

def test_every_exported_name_resolves():
    for name in P.__all__:
        assert getattr(P, name) is not None, name


def test_exception_hierarchy():
    for exc in (P.InvalidSearchSpaceError, P.EmptyHistogramError, P.InvalidImageShapeError,
                P.OptimizationError, P.IncompatibleStrategyError):
        assert issubclass(exc, P.PetrouError)


def test_version_is_semver_like():
    parts = P.__version__.split(".")
    assert len(parts) == 3 and all(p.isdigit() for p in parts)
