# petrou

**petrou** is a Python library for grey-level image thresholding. It provides:

- **Criteria**: Otsu, Shannon (Kapur), Tsallis, MASI, Rényi and Kaniadakis entropies; normalized graph cut (Ncut); and two long-range max–min criteria, Shannon–MASI and Shannon–Tsallis.
- **Optimizers**: exhaustive search, simulated annealing, PSO, PSO with Lévy flight, Harris Hawks Optimization and differential evolution. All of them share one `SearchSpace` interface.
- **Bi-level and multi-level thresholding**, segmentation metrics (with or without a ground truth) and a line-profile tool.

```
pip install petrou
pip install "petrou[vis]"   # optional: OpenCV, only for the line-profile overlay
```

Requires Python ≥ 3.8 and NumPy ≥ 1.20.

---

## Contents

1. [Quick start](#1-quick-start)
2. [Bi-level thresholding](#2-bi-level-thresholding)
3. [Choosing the entropic index](#3-choosing-the-entropic-index)
4. [Optimizers](#4-optimizers)
5. [Multi-level thresholding](#5-multi-level-thresholding)
6. [Metrics](#6-metrics)
7. [Objectives and search spaces (low-level API)](#7-objectives-and-search-spaces-low-level-api)
8. [Line profile](#8-line-profile)
9. [Errors](#9-errors)
10. [References](#10-references)
11. [Development](#11-development)

---

## 1. Quick start

```python
import numpy as np
from PIL import Image
import petrou

img = np.array(Image.open("image.png").convert("L"))      # uint8, grey levels 0..255

otsu = petrou.find_otsu_threshold(img)
print(otsu.threshold, otsu.score)                          # e.g. 118  2734.5
mask = img > otsu.threshold                                # foreground = brighter class

tsallis = petrou.find_tsallis_threshold(img)               # q estimated from the histogram
print(tsallis.threshold, tsallis.params["q"])

lr = petrou.find_long_range_shannon_masi_threshold(img, optimizer_config={"seed": 0})
print(lr.threshold, lr.params)                             # {"r": ..., "uniformity": ...}
```

Every symbol is available from the top-level package (`petrou.find_otsu_threshold`) and from the submodule that owns it (`petrou.thresholding.bi_level.find_otsu_threshold`).

**Input images.** Each finder takes a grey-level array of any shape with values in `[0, 255]`. Integer and float dtypes are both accepted. The finder rejects the following with `InvalidImageError`:
- NaN or infinite values;
- values outside `[0, 255]`;
- boolean masks;
- float images normalised to `[0, 1]`. Multiply these by 255 first.

---

## 2. Bi-level thresholding

Every `find_*_threshold` returns a `ThresholdResult`:

```python
@dataclass
class ThresholdResult:
    threshold: int      # apply as  img > threshold
    score: float        # criterion value at the threshold (higher = better)
    params: dict        # resolved parameters, e.g. {"q": 0.8}; see below
    optimizer: str      # which optimizer produced it
```

| Finder | Criterion | Parameter | Default strategy |
|---|---|---|---|
| `find_otsu_threshold` | between-class variance | — | — |
| `find_shannon_threshold` | Shannon / Kapur entropy | — | — |
| `find_tsallis_threshold` | Tsallis entropy | `q` | `"automatic"` |
| `find_masi_threshold` | MASI entropy | `r` | `"adaptive"` |
| `find_renyi_threshold` | Rényi entropy | `alpha` | `"fixed"` (0.7) |
| `find_kaniadakis_threshold` | Kaniadakis entropy | `kappa` | `"fixed"` (0.8) |
| `find_ncut_threshold` | normalized graph cut | — | — |
| `find_long_range_shannon_masi_threshold` | min(Shannon, MASI) long-range | `r` | `"anneal"` |
| `find_long_range_shannon_tsallis_threshold` | min(Shannon, Tsallis) long-range | `q` | `"quality"` |

Common keyword arguments:

- `optimizer`: one of `"exhaustive"` (the default for single-criterion finders), `"sa"`, `"pso"`, `"psolf"`, `"hho"` or `"de"`.
- `search_range=(lo, hi)`: half-open `[lo, hi)` for every optimizer. It is narrowed to the grey levels the image actually occupies, because a threshold outside them puts every pixel in one class.
- `optimizer_config`: a dict of optimizer settings (see [§4](#4-optimizers)). `seed` and `random_state` are interchangeable. `t_step` sets the threshold perturbation step. Unknown keys raise `IncompatibleStrategyError` and the message lists the valid ones.

```python
petrou.find_otsu_threshold(img)                                   # exact, vectorised
petrou.find_otsu_threshold(img, optimizer="de", optimizer_config={"seed": 0})
petrou.find_shannon_threshold(img, search_range=(20, 200))
petrou.find_ncut_threshold(img, r=2, d_i=625.0, d_x=4.0)          # Tao, Jin & Liu (2007) weights
```

### Long-range criteria

Shannon entropy (short-range correlation) is applied to one class and MASI or Tsallis entropy (long-range correlation) to the other. The threshold maximises the minimum of the two. `masi_side` / `tsallis_side` (`"foreground"` or `"background"`) selects which class gets the long-range entropy. No rule picks the side in advance, so compare both, e.g. with `uniformity_measure`.

```python
r1 = petrou.find_long_range_shannon_masi_threshold(img, masi_side="foreground")
r2 = petrou.find_long_range_shannon_masi_threshold(img, masi_side="background")
best = max((r1, r2), key=lambda r: r.params["uniformity"])
```

`find_long_range_shannon_masi_threshold` defaults to `r_strategy="anneal"`, which implements Algorithm 1 of Ferreira Júnior et al. (2025):
- simulated annealing runs over `r` only, and `t` is solved exactly for each candidate `r`;
- each candidate is judged by the uniformity measure, or by misclassification error when `ground_truth=` is given;
- defaults come from the paper's Table 5: `r_init=1.5`, `d=0.1`, `T_init=100`, `T_min=1e-3`, `alpha=0.99`, `markov_length=20`, `max_iter=100`, `E_ref=0`, `UM_ref=1`.

Override any of them through `optimizer_config`:

```python
petrou.find_long_range_shannon_masi_threshold(img, optimizer_config={"seed": 0, "r_init": 1.2, "max_iter": 50})
petrou.find_long_range_shannon_masi_threshold(img, ground_truth=gt_mask)              # judge r by ME
petrou.find_long_range_shannon_masi_threshold(img, r_strategy="fixed", r_fixed=1.1,
                                              optimizer="exhaustive")                 # no search over r
```

---

## 3. Choosing the entropic index

The parametric finders accept an `*_strategy` argument (`q_strategy`, `r_strategy`, `alpha_strategy`, `kappa_strategy`):

| Strategy | What happens | Available in |
|---|---|---|
| `"fixed"` | use `*_fixed` | all parametric finders |
| `"automatic"` | `q` from `tsallis_q_automatic` (Rodrigues & Giraldi, 2009) | Tsallis |
| `"adaptive"` | `r` from `masi_r_adaptive` (Lei et al., 2024; Hegazy & Gabr, 2025) | MASI |
| `"quality"` | a stochastic optimizer searches the index alone; for each candidate, `t` is solved exactly and the segmentation is scored by the uniformity measure, or by misclassification error against `ground_truth` | all parametric finders |
| `"anneal"` | the paper's Algorithm 1 (see [§2](#long-range-criteria)) | long-range Shannon–MASI |
| `"optimize"` | joint stochastic search over `(index, t)` on the criterion value itself | all parametric finders |

```python
res = petrou.find_tsallis_threshold(img, q_strategy="quality", optimizer="de",
                                    optimizer_config={"seed": 0})
res.params        # {"q": ..., "uniformity": ...}

res = petrou.find_renyi_threshold(img, alpha_strategy="quality", optimizer="pso",
                                  ground_truth=gt_mask, optimizer_config={"seed": 0})
res.params        # {"alpha": ..., "error": ...}
```

Prefer `"quality"` to `"optimize"`. An entropy's scale grows with its own index, so maximising the criterion over `(index, t)` jointly drives the index to the edge of its bounds. `"quality"` judges the index by the segmentation it produces instead. `"quality"` and `"optimize"` both need a stochastic optimizer. `"fixed"`, `"automatic"` and `"adaptive"` work with every optimizer, including `"exhaustive"`.

---

## 4. Optimizers

| Name | Function / class | Accepted `optimizer_config` keys (besides `seed` / `random_state`, `t_step`) |
|---|---|---|
| `"exhaustive"` | `exhaustive_search` | — |
| `"sa"` | `simulated_annealing` | `T_init`, `T_min`, `alpha`, `markov_length`, `max_iter`, `boltzmann_k`, `perturbation`, `chi0`, `auto_samples` |
| `"pso"` | `PSO` | `n_particles` (20), `max_iterations` (100), `k`, `v_max`, `c1`, `c2` |
| `"psolf"` | `PSOLF` | `n_particles` (25), `max_iterations` (100), `c1`, `c2`, `beta`, `levy_probability` |
| `"hho"` | `harris_hawks_optimization` | `population_size` (20), `max_iter` (100), `beta` |
| `"de"` | `differential_evolution` | `population_size` (20), `max_iter` (100), `F`, `Cr` |

Notes:

- **SA temperature.** By default `T_init=100` (Zhang et al.), which suits Otsu-scale scores. On entropy-scale objectives, use `T_init="auto"`: it computes the initial temperature from the objective's own scale (Ben-Ameur, 2004), controlled by `chi0` (target acceptance, 0.8) and `auto_samples`. `*_strategy="quality"` uses `"auto"` automatically.
- **DE** is classical DE/rand/1/bin (Storn & Price, 1997). It is generational, with donors drawn from the previous generation. The standalone function defaults to the settings of Rahnamayan et al. (2006): `population_size=40`, `F=0.9`, `Cr=0.9`.
- **PSO inertia** strategies are pluggable via `InertiaRegistry`. Built-ins: a constant float, `"random"`, `"linearly decreasing"`, `"global-local best"`, `"chaotic descending"`, `"chaotic random"` (Marini & Walczak, 2015) and `"psolf"`.

The optimizers can be used directly on any objective:

```python
from petrou import SearchSpace, differential_evolution

space = SearchSpace([
    {"name": "x", "type": "float", "bounds": (-5.0, 5.0), "step": 0.1},
    {"name": "n", "type": "int",   "bounds": (0, 10),     "step": 1},
])
best, score = differential_evolution(lambda s: -(s[0] - 1) ** 2 - (s[1] - 3) ** 2, space, random_state=0)
space.decode(best)          # {"x": 1.0..., "n": 3}
```

Every optimizer accepts `return_history=True` (PSO/PSOLF: `optimize(..., return_history=True)`) to also return per-iteration best scores.

---

## 5. Multi-level thresholding

`multilevel_otsu`, `multilevel_shannon`, `multilevel_tsallis`, `multilevel_masi`, `multilevel_renyi` and `multilevel_kaniadakis` split the image into `k` classes by recursive bisection with the matching bi-level finder. Each one forwards the finder's keyword arguments, except `ground_truth`.

```python
segmented, info = petrou.multilevel_otsu(img, k=4)
info["thresholds"]          # sorted, e.g. [62, 118, 187]
segmented                   # float32, each pixel replaced by its class mean

petrou.multilevel_tsallis(img, k=3, q_strategy="quality", optimizer="de", optimizer_config={"seed": 0})
```

If a region cannot be split any further (for example, a single grey level), it becomes a final class. A `RuntimeWarning` reports when fewer than `k - 1` thresholds exist.

---

## 6. Metrics

**With a ground truth.** Each function takes `(segmented, ground_truth)`. Non-zero pixels count as foreground.

```python
from petrou import (misclassification_error, false_positive_rate, false_negative_rate,
                    jaccard_index, dice_coefficient, dice_loss, detect_gt_polarity)

seg = img > petrou.find_otsu_threshold(img).threshold
inv = detect_gt_polarity(seg, gt)                 # True if gt marks the dark class as foreground
misclassification_error(seg, gt, invert_gt=inv)   # lower is better
jaccard_index(seg, gt, invert_gt=inv)             # higher is better
```

**Without a ground truth.** `uniformity_measure(img, t)` is the uniformity measure (UM) of the split `img > t`:

`UM = 1 − 2(σ_A² + σ_B²) / (N · (I_max − I_min)²)`

Higher is better.

---

## 7. Objectives and search spaces (low-level API)

Objectives take a 256-bin absolute-frequency histogram, compute it once and evaluate it many times. Higher is better for all of them.

```python
hist, _ = np.histogram(img, bins=256, range=(0, 256))

petrou.otsu_criterion(hist)                  # all 256 thresholds at once (vectorised)
petrou.otsu_criterion(hist, 128)             # one threshold; equals the vectorised [128]
petrou.shannon_entropy(hist, 128)
petrou.tsallis_entropy(hist, 1.5, 128)
petrou.masi_entropy(hist, 0.8, 128)
petrou.renyi_entropy(hist, 0.7, 128)
petrou.kaniadakis_entropy(hist, 0.8, 128)
petrou.long_range_correlation_shannon_masi(hist, 1.1, 128, masi_side="foreground")
petrou.long_range_correlation_shannon_tsallis(hist, 0.8, 128, tsallis_side="foreground")

q, ratio = petrou.tsallis_q_automatic(hist)
r = petrou.masi_r_adaptive(hist)
```

A class with no pixels scores 0, so degenerate splits never win.

`SearchSpace` describes the variables an optimizer moves. Each variable has a `name`, a `type` (`"float"` or `"int"`), inclusive `bounds` and a perturbation `step`. Optimizers work on raw `float64` state vectors. Call `space.decode(state)` once at the end to get typed values.

---

## 8. Line profile

```python
intensities, vis, pt1, pt2 = petrou.line_profile_bresenham(img, (10, 50), (490, 400))
intensities, vis, pt1, pt2 = petrou.line_profile_bresenham(img)    # random endpoints
```

`vis` is a BGR image with the line drawn, or `None` with a `RuntimeWarning` when `opencv-python` is not installed.

---

## 9. Errors

All exceptions derive from `PetrouError`. Most also derive from `ValueError`, so existing `except ValueError` blocks keep working.

| Exception | Raised when |
|---|---|
| `InvalidImageError` | NaN/inf, grey levels outside `[0, 255]`, boolean masks, float images in `[0, 1]`, a one-class `ground_truth` |
| `InvalidImageShapeError` (subclass of the above) | wrong array shape, e.g. a `ground_truth` that does not match the image |
| `EmptyHistogramError` | the image region has no pixels |
| `DegenerateRegionError` | no threshold in `search_range` splits the region |
| `IncompatibleStrategyError` | unknown strategy/optimizer/config key, or a strategy the chosen optimizer cannot run |
| `InvalidSearchSpaceError` | malformed `SearchSpace` variable |
| `OptimizationError` (`RuntimeError`) | the objective raised on the optimizer's first evaluation |

---

## 10. References

Criteria
- Otsu, N. (1979). A threshold selection method from gray-level histograms. *IEEE Trans. SMC* 9(1), 62–66.
- Kapur, J. N., Sahoo, P. K. & Wong, A. K. C. (1985). *Computer Vision, Graphics, and Image Processing* 29, 273–285.
- Albuquerque, M. P. de, Esquef, I. A., Gesualdi Mello, A. R. & Albuquerque, M. P. de (2004). Image thresholding using Tsallis entropy. *Pattern Recognition Letters* 25, 1059–1065.
- Rodrigues, P. S. & Giraldi, G. A. (2009). Computing the q-index for Tsallis nonextensive image segmentation. *SIBGRAPI 2009*, 232–237. (`tsallis_q_automatic`)
- Masi, M. (2005). A step beyond Tsallis and Rényi entropies. *Physics Letters A* 338, 217–224.
- Lei et al. (2024). *J. Visual Communication and Image Representation* 98. (`masi_r_adaptive`)
- Hegazy & Gabr (2025). Enhancing image thresholding with Masi entropy: an empirical approach to parameter selection. *WSCG 2025*.
- Sahoo, P. K., Wilkins, C. & Yeager, J. (1997). Threshold selection using Rényi's entropy. *Pattern Recognition* 30(1), 71–84.
- Lei & Fan (2020). *Soft Computing* 24, 7305–7318. doi:10.1007/s00500-019-04351-2 (Kaniadakis)
- Tao, W., Jin, H. & Liu, L. (2007). *ICASSP 2007*. doi:10.1109/ICASSP.2007.365980 (Ncut)
- Lin & Ou (2012). *Signal Processing* 92, 2931–2939. (Shannon–Tsallis long-range)
- Ferreira Júnior, Mello, Silva Ribeiro & Giraldi (2025). A Masi-entropy image thresholding based on long-range correlation. *Entropy* 27(12), 1203. doi:10.3390/e27121203 (Shannon–MASI long-range, Algorithm 1, uniformity measure)

Optimizers
- Ben-Ameur, W. (2004). Computing the initial temperature of simulated annealing. *Computational Optimization and Applications* 29, 369–385.
- Zhang et al. (2016). *Lecture Notes in Electrical Engineering* 359. doi:10.1007/978-3-662-48386-2_24 (SA defaults)
- Storn, R. & Price, K. (1997). Differential evolution. *Journal of Global Optimization* 11, 341–359.
- Rahnamayan, S., Tizhoosh, H. R. & Salama, M. M. A. (2006). *IPCV 2006*, vol. 1, 244–249. (DE settings)
- Jensi, R. & Jiji, G. W. (2016). An enhanced particle swarm optimization with Lévy flight for global optimization. *Applied Soft Computing* 43, 248–261.
- Heidari, A. A. et al. (2019). Harris hawks optimization. *Future Generation Computer Systems* 97, 849–872.
- Marini, F. & Walczak, B. (2015). Particle swarm optimization (PSO): a tutorial. *Chemometrics and Intelligent Laboratory Systems* 149, 153–165. (inertia strategies)

---

## 11. Development

```
pip install -e ".[dev]"
pre-commit install          # ruff, codespell and file hygiene on every commit
pytest                      # full suite; "pytest -m 'not slow'" for a quick run
```

Tests marked `known_bug` are strict `xfail`s that document open issues. A fix makes them fail with XPASS, which is the cue to remove the marker. CI runs lint, the test matrix (Python 3.8–3.13 on Linux, plus macOS and Windows), the package build and the docs build. Releases are published from `v*` tags.

**Adding an optimizer.** Implement it on top of `SearchSpace`. A function should return `(best_state, best_score)`, or a `SwarmOptimizer` subclass should implement `_apply_update`. Then add one entry to `_OPTIMIZERS` in `petrou/thresholding/bi_level.py`. Every bi-level finder, every strategy and the multi-level wrappers pick it up from there.

**Adding a criterion.** Add the scalar objective to `petrou/objectives/` and a finder that calls `_search(...)`, using `find_shannon_threshold` as the model. If the criterion has an entropic index, also add its vectorised form to `_ClassTable` / `_all_t_scores` in `petrou/objectives/entropy.py`; `*_strategy="quality"` needs it.

License: Apache-2.0.
