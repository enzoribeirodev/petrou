"""
petrou
======
Image thresholding and segmentation optimization.

Import everything from here — no need to touch submodules for day-to-day use::

    from petrou import (
        SearchSpace,
        find_otsu_threshold, find_tsallis_threshold, find_masi_threshold,
        multilevel_otsu, multilevel_tsallis, multilevel_masi,
        PSO, InertiaRegistry, simulated_annealing, exhaustive_search,
        jaccard_index, dice_coefficient,
    )
"""


# Exceptions
from petrou.exceptions import (
    PetrouError,
    InvalidSearchSpaceError,
    EmptyHistogramError,
    InvalidImageError,
    InvalidImageShapeError,
    DegenerateRegionError,
    OptimizationError,
    IncompatibleStrategyError,
)

# Optimization
from petrou.optimization import (
    SearchSpace,
    VariableDef,
    simulated_annealing,
    exhaustive_search,
    PSO,
    InertiaRegistry,
    PSOLF,
    harris_hawks_optimization,
    differential_evolution,
)

# Objectives
from petrou.objectives import (
    otsu_criterion,
    shannon_entropy,
    tsallis_entropy,
    tsallis_q_automatic,
    masi_entropy,
    masi_r_adaptive,
    long_range_correlation_shannon_masi,
    long_range_correlation_shannon_tsallis,
    renyi_entropy,
    kaniadakis_entropy,
    ncut_edges,
    ncut_weight_matrix,
    ncut_criterion,
)

# Thresholding
from petrou.thresholding import (
    ThresholdResult,
    find_otsu_threshold,
    find_shannon_threshold,
    find_tsallis_threshold,
    find_masi_threshold,
    find_renyi_threshold,
    find_kaniadakis_threshold,
    find_ncut_threshold,
    find_long_range_shannon_masi_threshold,
    find_long_range_shannon_tsallis_threshold,
    multilevel_otsu,
    multilevel_shannon,
    multilevel_tsallis,
    multilevel_masi,
    multilevel_renyi,
    multilevel_kaniadakis,
)

# Metrics
from petrou.metrics import (
    detect_gt_polarity,
    misclassification_error,
    false_positive_rate,
    false_negative_rate,
    jaccard_index,
    dice_coefficient,
    dice_loss,
    uniformity_measure,
)

# Analysis
from petrou.analysis import line_profile_bresenham

__version__ = "0.1.3"

__all__ = [
    # exceptions
    "PetrouError", "InvalidSearchSpaceError", "EmptyHistogramError",
    "InvalidImageError", "InvalidImageShapeError", "DegenerateRegionError",
    "OptimizationError", "IncompatibleStrategyError",
    # optimization
    "SearchSpace", "VariableDef",
    "simulated_annealing", "exhaustive_search",
    "PSO", "InertiaRegistry", "PSOLF", "harris_hawks_optimization",
    "differential_evolution",
    # objectives
    "otsu_criterion",
    "shannon_entropy",
    "tsallis_entropy", "tsallis_q_automatic",
    "masi_entropy", "masi_r_adaptive", "long_range_correlation_shannon_masi",
    "long_range_correlation_shannon_tsallis",
    "renyi_entropy", "kaniadakis_entropy",
    "ncut_edges", "ncut_weight_matrix", "ncut_criterion",
    # thresholding
    "ThresholdResult",
    "find_otsu_threshold", "find_shannon_threshold",
    "find_tsallis_threshold", "find_masi_threshold",
    "find_renyi_threshold", "find_kaniadakis_threshold",
    "find_ncut_threshold", "find_long_range_shannon_masi_threshold",
    "find_long_range_shannon_tsallis_threshold",
    "multilevel_otsu", "multilevel_shannon",
    "multilevel_tsallis", "multilevel_masi",
    "multilevel_renyi", "multilevel_kaniadakis",
    # metrics
    "detect_gt_polarity",
    "misclassification_error", "false_positive_rate", "false_negative_rate",
    "jaccard_index", "dice_coefficient", "dice_loss",
    "uniformity_measure",
    # analysis
    "line_profile_bresenham",
]
