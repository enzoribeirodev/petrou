# Changelog

All notable changes to petrou are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow [SemVer](https://semver.org/).

## [0.2.0] - unreleased

### Fixed
- **Tsallis (q > 1) and Ncut picked degenerate thresholds.** At the brightest occupied grey level,
  `1 - cumsum(p)` is ~1e-16 instead of 0, so the empty-foreground guard never fired: Tsallis scored the
  empty class as `1/(q-1)` (its maximum) and Ncut produced impossible positive scores. Class emptiness
  is now decided on exact pixel counts in every objective.
- **Multi-level engine no longer hangs.** A region that could not be split further (e.g. a constant
  image) made `multilevel_*` loop forever. Such regions are now final classes, and a `RuntimeWarning`
  reports when fewer than `k - 1` thresholds exist.
- **Two-level images.** Entropy criteria score every split of a two-level image as 0; the tie used to
  resolve to `t = search_range[0]`, labelling every pixel as foreground. The search is now restricted
  to thresholds that actually split the region's occupied grey levels.
- `search_range` is half-open `[lo, hi)` for every optimizer, as documented (stochastic optimizers
  could previously return `hi`).
- `otsu_criterion(hist, t)` now equals `otsu_criterion(hist)[t]` exactly and is never negative.
- `masi_r_adaptive` follows Lei et al. (2024) / Hegazy & Gabr (2025): it falls back to `r = 1.2` when
  `r` would be 0, 1 or undefined (it returned 0.0 or 1.0).
- Differential Evolution is generational as in Storn & Price (1997): donors come from generation G
  only (the population used to be updated in place mid-generation). Donor sampling is O(1).

### Changed
- `find_long_range_shannon_masi_threshold` now follows Algorithm 1 of Ferreira Júnior et al. (2025)
  by default (`r_strategy="anneal"`): simulated annealing over `r` only, with `t_opt(r)` solved exactly
  for each candidate and candidates judged by the uniformity measure, or by misclassification error
  when `ground_truth=` is given. Defaults come from the paper's Table 5. The previous joint `(r, t)`
  search is still available as `r_strategy="optimize"`.
- `find_long_range_shannon_tsallis_threshold` defaults to `q_strategy="quality"` (see below) instead
  of the joint `(q, t)` search.

### Added
- `*_strategy="quality"` in the Tsallis, MASI, Rényi, Kaniadakis and both long-range finders: any
  stochastic optimizer searches the entropic index alone, the threshold is solved exactly for each
  candidate, and the candidate is judged by the uniformity measure, or by misclassification error
  with the new `ground_truth=` argument. Also usable through `multilevel_*`.
- Input validation: `InvalidImageError` for NaN/inf, negative or > 255 grey levels, boolean masks and
  float images normalised to [0, 1] (these were silently mis-binned). `InvalidImageShapeError` now
  derives from it.
- `DegenerateRegionError` when no threshold in `search_range` splits the region.
- `simulated_annealing(T_init="auto")`: initial temperature from Ben-Ameur (2004), with `chi0` and
  `auto_samples`. The default stays `T_init=100`.
- `optimizer_config` accepts `seed` and `random_state` interchangeably for every optimizer; unknown
  keys raise `IncompatibleStrategyError` listing the valid ones (they leaked as `TypeError`).
- Argument validation in SA, PSO/PSOLF, HHO and DE (zero iterations or particles used to return `None`).
- Test suite (pytest), ruff lint, pre-commit hooks, GitHub Actions CI and a PyPI Trusted Publishing
  release workflow.

### Deprecated
- `optimizer_config={"step": ...}` in `find_otsu_threshold`; use `t_step` like every other finder.

### Known issues (tracked as strict-xfail tests)
- Joint `*_strategy="optimize"` in the Tsallis, Rényi, Kaniadakis and Tsallis-Shannon finders drives
  the entropic index to a search bound (q, alpha -> 0.01, kappa -> 0.99), because the entropy's scale
  grows with its own index. Use `*_strategy="quality"` to choose the index.
- The default `T_init=100` (from Zhang et al. 2015, tuned for Otsu-scale scores) makes SA a random
  walk on entropy-scale objectives; `T_init="auto"` fixes this but is opt-in.

## [0.1.3]
Earlier history: see `git log`.
