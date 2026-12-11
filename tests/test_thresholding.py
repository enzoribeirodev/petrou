"""Threshold finders and the multi-level engine."""

from __future__ import annotations

import subprocess
import sys
import textwrap

import numpy as np
import pytest

import petrou as P

MODES = (70, 180)  # see conftest.bimodal_img

DETERMINISTIC = [
    ("otsu", P.find_otsu_threshold, {}),
    ("shannon", P.find_shannon_threshold, {}),
    ("tsallis-auto", P.find_tsallis_threshold, {}),
    ("tsallis-fixed", P.find_tsallis_threshold, {"q_strategy": "fixed", "q_fixed": 0.8}),
    ("masi-adaptive", P.find_masi_threshold, {}),
    ("masi-fixed", P.find_masi_threshold, {"r_strategy": "fixed", "r_fixed": 0.8}),
    ("renyi", P.find_renyi_threshold, {}),
    ("kaniadakis", P.find_kaniadakis_threshold, {}),
    ("ncut", P.find_ncut_threshold, {}),
]

# The long-range criteria are max-min trade-offs: they balance the two sides' entropies, so their
# optimum is image-dependent and need not sit between the modes (Ferreira Júnior et al., 2025).
LONG_RANGE = [
    (P.find_long_range_shannon_masi_threshold, {"r_strategy": "fixed", "r_fixed": 1.2}),
    (P.find_long_range_shannon_masi_threshold, {"r_strategy": "fixed", "r_fixed": 1.2, "masi_side": "background"}),
    (P.find_long_range_shannon_tsallis_threshold, {"q_strategy": "fixed", "q_fixed": 0.8}),
    (P.find_long_range_shannon_tsallis_threshold,
     {"q_strategy": "fixed", "q_fixed": 0.8, "tsallis_side": "background"}),
]


@pytest.mark.parametrize(("name", "finder", "kw"), DETERMINISTIC, ids=[d[0] for d in DETERMINISTIC])
def test_threshold_between_modes(name, finder, kw, bimodal_img):
    res = finder(bimodal_img, **kw)
    assert isinstance(res, P.ThresholdResult)
    assert MODES[0] < res.threshold < MODES[1], name
    assert np.isfinite(res.score)
    assert res.optimizer == kw.get("optimizer", "exhaustive")


@pytest.mark.parametrize(("finder", "kw"), LONG_RANGE)
def test_long_range_max_min_optimum_is_a_maximum(finder, kw, bimodal_img):
    res = finder(bimodal_img, optimizer="exhaustive", **kw)
    assert 1 <= res.threshold < 255
    assert res.score > 0


def test_otsu_ncut_renyi_split_two_level_image(square_img):
    assert 50 <= P.find_otsu_threshold(square_img).threshold < 200
    assert 50 <= P.find_renyi_threshold(square_img).threshold < 200
    assert 50 <= P.find_ncut_threshold(square_img).threshold < 200


ENTROPY_FINDERS = [d for d in DETERMINISTIC if d[0] not in ("otsu", "ncut", "renyi")]  # Renyi: eps breaks the tie


# Regression: every split of a two-level image has zero entropy on each side; the all-zero tie used to
# resolve to t=search_range[0]=1, labelling everything foreground. Fixed by _effective_range.
@pytest.mark.parametrize(("name", "finder", "kw"), ENTROPY_FINDERS, ids=[d[0] for d in ENTROPY_FINDERS])
def test_entropy_finders_split_two_level_image(name, finder, kw, square_img):
    t = finder(square_img, **kw).threshold
    assert 50 <= t < 200, name


@pytest.mark.parametrize("opt", ["sa", "pso", "psolf", "hho", "de"])
def test_stochastic_otsu_close_to_exhaustive(opt, bimodal_img):
    exact = P.find_otsu_threshold(bimodal_img)
    seed_key = "seed" if opt in ("pso", "psolf") else "random_state"
    cfg = {seed_key: 0}
    if opt == "sa":  # explicit settings: the default T_init is scale-dependent (see known_bug below)
        cfg.update(T_init=10.0, max_iter=2000)
    res = P.find_otsu_threshold(bimodal_img, optimizer=opt, optimizer_config=cfg)
    assert res.score >= 0.99 * exact.score
    assert res.optimizer == opt


@pytest.mark.parametrize("opt", ["sa", "pso", "psolf", "hho", "de"])
def test_joint_parameter_optimisation_runs(opt, bimodal_img):
    seed_key = "seed" if opt in ("pso", "psolf") else "random_state"
    res = P.find_tsallis_threshold(bimodal_img, q_strategy="optimize", optimizer=opt,
                                   optimizer_config={seed_key: 0})
    assert 0.01 <= res.params["q"] <= 3.0
    assert 1 <= res.threshold <= 255


def test_optimizer_config_is_not_mutated(bimodal_img):
    cfg = {"t_step": 3, "seed": 0}
    P.find_shannon_threshold(bimodal_img, optimizer="pso", optimizer_config=cfg)
    assert cfg == {"t_step": 3, "seed": 0}


@pytest.mark.parametrize(
    "call",
    [
        lambda img: P.find_tsallis_threshold(img, q_strategy="optimize"),
        lambda img: P.find_masi_threshold(img, r_strategy="optimize"),
        lambda img: P.find_renyi_threshold(img, alpha_strategy="optimize"),
        lambda img: P.find_kaniadakis_threshold(img, kappa_strategy="optimize"),
        lambda img: P.find_long_range_shannon_masi_threshold(img, optimizer="exhaustive"),
        lambda img: P.find_tsallis_threshold(img, q_strategy="fixed"),
        lambda img: P.find_masi_threshold(img, r_strategy="bogus"),
        lambda img: P.find_long_range_shannon_masi_threshold(img, masi_side="left"),
        lambda img: P.find_otsu_threshold(img, optimizer="bogus"),
    ],
)
def test_incompatible_strategies_raise(call, bimodal_img):
    with pytest.raises(P.IncompatibleStrategyError):
        call(bimodal_img)


def test_empty_region_raises():
    with pytest.raises(P.EmptyHistogramError):
        P.find_otsu_threshold(np.array([], dtype=np.uint8))


def test_ncut_requires_2d(bimodal_img):
    with pytest.raises(P.InvalidImageShapeError):
        P.find_ncut_threshold(bimodal_img.ravel())


# --------------------------------------------------------------------------- known bugs (strict xfail)

# --------------------------------------------------------------------------- input validation

@pytest.mark.parametrize(
    "make",
    [
        lambda img: img / 255.0,                                  # normalised float
        lambda img: img.astype(np.uint16) * 256,                  # 16-bit range
        lambda img: img.astype(np.int16) - 10,                    # negative levels
        lambda img: np.where(img > 100, np.nan, img.astype(float)),
        lambda img: img > 100,                                     # boolean mask
    ],
    ids=["float01", "uint16", "negative", "nan", "bool"],
)
@pytest.mark.parametrize("finder", [P.find_otsu_threshold, P.find_shannon_threshold, P.find_ncut_threshold])
def test_invalid_images_rejected(make, finder, bimodal_img):
    with pytest.raises(P.InvalidImageError):
        finder(make(bimodal_img))


def test_float_image_in_8bit_range_is_accepted(bimodal_img):
    assert P.find_otsu_threshold(bimodal_img.astype(np.float64)).threshold == \
        P.find_otsu_threshold(bimodal_img).threshold


def test_constant_region_is_degenerate():
    with pytest.raises(P.DegenerateRegionError):
        P.find_otsu_threshold(np.full((8, 8), 128, np.uint8))


# --------------------------------------------------------------------------- optimizer_config handling

def test_unknown_config_key_is_a_petrou_error(bimodal_img):
    with pytest.raises(P.IncompatibleStrategyError, match="bogus"):
        P.find_otsu_threshold(bimodal_img, optimizer="pso", optimizer_config={"bogus": 1})


@pytest.mark.parametrize("opt", ["sa", "pso", "psolf", "hho", "de"])
def test_seed_aliases_are_interchangeable(opt, bimodal_img):
    a = P.find_shannon_threshold(bimodal_img, optimizer=opt, optimizer_config={"seed": 3})
    b = P.find_shannon_threshold(bimodal_img, optimizer=opt, optimizer_config={"random_state": 3})
    assert (a.threshold, a.score) == (b.threshold, b.score)
    with pytest.raises(P.IncompatibleStrategyError):
        P.find_shannon_threshold(bimodal_img, optimizer=opt, optimizer_config={"seed": 1, "random_state": 1})


def test_otsu_legacy_step_key_still_works_but_warns(bimodal_img):
    with pytest.warns(DeprecationWarning, match="t_step"):
        P.find_otsu_threshold(bimodal_img, optimizer="sa", optimizer_config={"step": 3, "random_state": 0})


@pytest.mark.parametrize("opt", ["sa", "pso", "psolf", "hho", "de"])
def test_search_range_is_half_open_for_every_optimizer(opt, bimodal_img):
    for seed in range(5):
        t = P.find_otsu_threshold(bimodal_img, optimizer=opt, search_range=(120, 122),
                                  optimizer_config={"seed": seed}).threshold
        assert t in (120, 121)


def test_single_candidate_threshold_with_stochastic_optimizer(bimodal_img):
    res = P.find_tsallis_threshold(bimodal_img, q_strategy="optimize", optimizer="pso",
                                   search_range=(120, 121), optimizer_config={"seed": 0})
    assert res.threshold == 120


JOINT = [
    ("q", P.find_tsallis_threshold, {"q_strategy": "optimize"}, (0.01, 3.0)),
    ("alpha", P.find_renyi_threshold, {"alpha_strategy": "optimize"}, (0.01, 3.0)),
    ("kappa", P.find_kaniadakis_threshold, {"kappa_strategy": "optimize"}, (0.01, 0.99)),
    ("q", P.find_long_range_shannon_tsallis_threshold, {"q_strategy": "optimize"}, (0.01, 3.0)),
]


@pytest.mark.known_bug
@pytest.mark.xfail(reason="maximising an entropy jointly with its own index is ill-posed: the entropy's scale grows "
                          "monotonically with the index, so the 'optimum' is the search bound (q,alpha -> 0.01, "
                          "kappa -> 0.99), not a property of the image")
@pytest.mark.parametrize(("name", "finder", "kw", "bounds"), JOINT, ids=[j[1].__name__ for j in JOINT])
def test_joint_parameter_optimum_is_interior(name, finder, kw, bounds, bimodal_img):
    res = finder(bimodal_img, optimizer="de", optimizer_config={"seed": 0}, **kw)
    lo, hi = bounds
    assert lo + 0.02 * (hi - lo) < res.params[name] < hi - 0.02 * (hi - lo)


R_BOUNDS = (0.01, 1.2)


def _lr_masi_hit_rate(img, n_seeds=20, **cfg):
    """Joint (r, t) SA vs a dense grid, on the criterion value itself."""
    hist, _ = np.histogram(img, bins=256, range=(0, 256))
    grid_best = max(P.long_range_correlation_shannon_masi(hist, r, t)
                    for r in np.linspace(*R_BOUNDS, 300) for t in range(1, 255))
    scores = [P.find_long_range_shannon_masi_threshold(img, r_strategy="optimize", r_bounds=R_BOUNDS,
                                                       optimizer_config={"random_state": s, **cfg}).score
              for s in range(n_seeds)]
    return float(np.mean(np.array(scores) >= 0.99 * grid_best))


@pytest.mark.slow
def test_auto_temperature_beats_fixed_default(bimodal_img):
    """Ben-Ameur T0 (T_init='auto') vs the Otsu-scale default T_init=100 (Zhang et al. 2015)."""
    fixed = _lr_masi_hit_rate(bimodal_img)
    auto = _lr_masi_hit_rate(bimodal_img, T_init="auto")
    assert auto >= 0.75
    assert auto > fixed


@pytest.mark.known_bug
@pytest.mark.slow
@pytest.mark.xfail(reason="default T_init=100 (Zhang et al. 2015, tuned for Otsu-scale scores) turns SA into a "
                          "random walk on entropy-scale scores (~5); T_init='auto' exists but is not the default")
def test_default_sa_reaches_grid_optimum_long_range_masi(bimodal_img):
    assert _lr_masi_hit_rate(bimodal_img) >= 0.75


# ------------------------------------------------- long-range MASI, Algorithm 1 (r_strategy="anneal")

def _lr_masi(img, **kw):
    kw.setdefault("optimizer_config", {"seed": 0})
    return P.find_long_range_shannon_masi_threshold(img, **kw)


@pytest.mark.parametrize("side", ["foreground", "background"])
def test_anneal_returns_exact_t_opt_of_returned_r(side, bimodal_img):
    res = _lr_masi(bimodal_img, masi_side=side)
    assert res.optimizer == "sa"
    hist, _ = np.histogram(bimodal_img, bins=256, range=(0, 256))
    scores = [P.long_range_correlation_shannon_masi(hist, res.params["r"], t, side) for t in range(256)]
    assert res.threshold == int(np.argmax(scores))
    assert res.score == pytest.approx(max(scores))
    assert res.params["uniformity"] == pytest.approx(P.uniformity_measure(bimodal_img, res.threshold))


def test_anneal_is_the_default_and_reproducible(bimodal_img):
    a = _lr_masi(bimodal_img)
    assert a == _lr_masi(bimodal_img, r_strategy="anneal")
    assert "uniformity" in a.params


def test_anneal_never_returns_a_worse_split_than_its_start(bimodal_img):
    start = _lr_masi(bimodal_img, optimizer_config={"max_iter": 0})
    assert start.params["r"] == 1.5  # Table 5 initial guess
    for seed in range(5):
        res = _lr_masi(bimodal_img, optimizer_config={"seed": seed})
        assert res.params["uniformity"] >= start.params["uniformity"]
        assert 0.01 <= res.params["r"] <= 3.0


@pytest.mark.parametrize("invert", [False, True])
def test_anneal_with_ground_truth_minimises_error(invert, bimodal_img):
    gt = bimodal_img > 125
    res = _lr_masi(bimodal_img, ground_truth=~gt if invert else gt)
    assert res.params["error"] < 0.02
    assert res.params["error"] == pytest.approx(P.misclassification_error(bimodal_img > res.threshold, gt))


def test_anneal_stops_at_reference_quality(bimodal_img):
    res = _lr_masi(bimodal_img, optimizer_config={"seed": 0, "UM_ref": 0.0, "r_init": 0.8})
    assert res.params["r"] == 0.8


@pytest.mark.parametrize(
    "kw",
    [
        {"optimizer": "pso"},
        {"optimizer_config": {"step": 1}},
        {"optimizer_config": {"seed": 0, "random_state": 0}},
    ],
)
def test_anneal_rejects_incompatible_settings(kw, bimodal_img):
    with pytest.raises(P.IncompatibleStrategyError):
        P.find_long_range_shannon_masi_threshold(bimodal_img, **kw)


@pytest.mark.parametrize("cfg", [{"d": 0}, {"alpha": 1.0}, {"markov_length": 0}, {"T_min": 0}])
def test_anneal_validates_config(cfg, bimodal_img):
    with pytest.raises(ValueError):
        _lr_masi(bimodal_img, optimizer_config=cfg)


def test_anneal_ground_truth_must_match_and_have_two_classes(bimodal_img):
    with pytest.raises(P.InvalidImageShapeError):
        _lr_masi(bimodal_img, ground_truth=np.ones((3, 3), dtype=bool))
    with pytest.raises(P.InvalidImageError):
        _lr_masi(bimodal_img, ground_truth=np.ones(bimodal_img.shape, dtype=bool))


SCALAR = {
    "tsallis": lambda h, p, t, n, side: P.tsallis_entropy(h, p, t, n),
    "masi": lambda h, p, t, n, side: P.masi_entropy(h, p, t, n),
    "renyi": lambda h, p, t, n, side: P.renyi_entropy(h, p, t, n),
    "kaniadakis": lambda h, p, t, n, side: P.kaniadakis_entropy(h, p, t),
    "long_range_masi": lambda h, p, t, n, side: P.long_range_correlation_shannon_masi(h, p, t, side, n),
    "long_range_tsallis": lambda h, p, t, n, side: P.long_range_correlation_shannon_tsallis(h, p, t, side, n),
}


@pytest.mark.parametrize("criterion", list(SCALAR))
def test_all_t_scores_match_scalar(criterion, bimodal_hist):
    from petrou.objectives.entropy import _all_t_scores, _ClassTable

    table = _ClassTable(bimodal_hist)
    indices = (0.0, 0.01, 0.3, 0.99) if criterion == "kaniadakis" else (0.01, 0.3, 0.9, 1.0, 1.1, 1.2, 1.5, 2.5)
    for p in indices:
        for noise in (True, False):
            for side in ("foreground", "background"):
                expected = np.array([SCALAR[criterion](bimodal_hist, p, t, noise, side) for t in range(256)])
                got = _all_t_scores(criterion, table, p, add_log_noise=noise, side=side)
                np.testing.assert_allclose(got, expected, rtol=1e-9, atol=1e-12)
                if criterion in ("masi", "long_range_masi"):  # same formula; vectorised log may differ by 1 ulp
                    np.testing.assert_allclose(got, expected, rtol=1e-15, atol=0)


# ------------------------------------------------ *_strategy="quality": index chosen by segmentation quality

QUALITY = [
    ("q", "tsallis", P.find_tsallis_threshold, {"q_strategy": "quality"}, (0.01, 3.0)),
    ("r", "masi", P.find_masi_threshold, {"r_strategy": "quality"}, (0.01, 3.0)),
    ("alpha", "renyi", P.find_renyi_threshold, {"alpha_strategy": "quality"}, (0.01, 3.0)),
    ("kappa", "kaniadakis", P.find_kaniadakis_threshold, {"kappa_strategy": "quality"}, (0.01, 0.99)),
    ("r", "long_range_masi", P.find_long_range_shannon_masi_threshold, {"r_strategy": "quality"}, (0.01, 3.0)),
    ("q", "long_range_tsallis", P.find_long_range_shannon_tsallis_threshold, {}, (0.01, 3.0)),
]
QUALITY_IDS = [q[1] for q in QUALITY]
CRITERION_KW = {"masi": {"add_log_noise": False}, "renyi": {"add_log_noise": False},
                "long_range_masi": {"add_log_noise": True}}


def _problem(img, criterion):
    from petrou.thresholding.bi_level import _IndexProblem

    hist, _ = np.histogram(img, bins=256, range=(0, 256))
    return _IndexProblem(img, hist, (1, 255), criterion, None, **CRITERION_KW.get(criterion, {}))


@pytest.mark.parametrize("opt", ["sa", "pso", "psolf", "hho", "de"])
@pytest.mark.parametrize(("name", "criterion", "finder", "kw", "bounds"), QUALITY, ids=QUALITY_IDS)
def test_quality_strategy_is_consistent(opt, name, criterion, finder, kw, bounds, bimodal_img):
    res = finder(bimodal_img, optimizer=opt, optimizer_config={"seed": 0}, **kw)
    assert res.optimizer == opt
    assert bounds[0] <= res.params[name] <= bounds[1]
    t_opt, score = _problem(bimodal_img, criterion).solve(res.params[name])
    assert (res.threshold, res.score) == (t_opt, pytest.approx(score))
    assert res.params["uniformity"] == pytest.approx(P.uniformity_measure(bimodal_img, res.threshold))


BROAD = [q for q in QUALITY if q[1] != "masi"]


@pytest.mark.parametrize("opt", ["pso", "de"])
@pytest.mark.parametrize(("name", "criterion", "finder", "kw", "bounds"), BROAD, ids=[q[1] for q in BROAD])
def test_quality_strategy_reaches_grid_optimum(opt, name, criterion, finder, kw, bounds, bimodal_img):
    problem = _problem(bimodal_img, criterion)
    grid = max(problem.quality(problem.solve(p)[0]) for p in np.linspace(*bounds, 2000))
    for seed in range(3):
        res = finder(bimodal_img, optimizer=opt, optimizer_config={"seed": seed}, **kw)
        assert res.params["uniformity"] >= grid - 1e-12


def test_quality_strategy_with_ground_truth(bimodal_img):
    gt = bimodal_img > 125
    res = P.find_tsallis_threshold(bimodal_img, q_strategy="quality", optimizer="de",
                                   optimizer_config={"seed": 0}, ground_truth=gt)
    assert res.params["error"] < 0.01
    assert "uniformity" not in res.params


@pytest.mark.parametrize(("name", "criterion", "finder", "kw", "bounds"), QUALITY, ids=QUALITY_IDS)
def test_quality_strategy_needs_a_stochastic_optimizer(name, criterion, finder, kw, bounds, bimodal_img):
    with pytest.raises(P.IncompatibleStrategyError):
        finder(bimodal_img, optimizer="exhaustive", **kw)


def test_long_range_tsallis_defaults_to_quality(bimodal_img):
    res = P.find_long_range_shannon_tsallis_threshold(bimodal_img, optimizer_config={"seed": 0})
    assert "uniformity" in res.params


# --------------------------------------------------------------------------- multi-level

MULTI = [
    P.multilevel_otsu, P.multilevel_shannon, P.multilevel_tsallis,
    P.multilevel_masi, P.multilevel_renyi, P.multilevel_kaniadakis,
]


@pytest.mark.parametrize("fn", MULTI, ids=lambda f: f.__name__)
@pytest.mark.parametrize("k", [2, 3, 4, 5])
def test_multilevel_shapes_and_sorted_thresholds(fn, k, bimodal_img):
    seg, info = fn(bimodal_img, k)
    assert seg.shape == bimodal_img.shape
    ts = info["thresholds"]
    assert ts == sorted(ts)
    assert len(ts) == k - 1
    assert len(np.unique(seg)) <= k


def test_multilevel_k_must_be_at_least_two(bimodal_img):
    with pytest.raises(ValueError):
        P.multilevel_otsu(bimodal_img, 1)


_HANG_SNIPPET = textwrap.dedent(
    """
    import numpy as np, petrou as P
    img = np.full((20, 20), 128, np.uint8)
    P.multilevel_otsu(img, 3)
    """
)


# Regression: the engine used to loop forever when a region could not be split further.
def test_multilevel_terminates_on_constant_image():
    # run in a subprocess so a hang cannot freeze the test session
    try:
        subprocess.run([sys.executable, "-c", _HANG_SNIPPET], timeout=10, check=True,
                       capture_output=True)
    except subprocess.TimeoutExpired:
        pytest.fail("multilevel_otsu did not terminate")


@pytest.mark.parametrize("fn", MULTI, ids=lambda f: f.__name__)
def test_multilevel_with_too_few_levels_returns_what_exists(fn, square_img):
    with pytest.warns(RuntimeWarning, match="Only 1 of the 3"):
        seg, info = fn(square_img, 4)
    assert len(info["thresholds"]) == 1
    assert set(np.unique(seg)) == {50.0, 200.0}


def test_multilevel_constant_image_in_process():
    with pytest.warns(RuntimeWarning, match="Only 0"):
        seg, info = P.multilevel_otsu(np.full((8, 8), 7, np.uint8), 3)
    assert info["thresholds"] == []
    assert np.all(seg == 7)
