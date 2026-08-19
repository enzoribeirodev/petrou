"""
petrou.metrics.uniformity
===========================
No-reference segmentation quality: the uniformity measure (UM).

Unlike every metric in :mod:`petrou.metrics.segmentation`, which compares a
segmentation against a ground-truth mask, UM needs no ground truth — it
only looks at the intra-region intensity variance of the split it is given.
Useful whenever a labeled reference isn't available, e.g. to compare the
two ``masi_side`` variants of
:func:`~petrou.thresholding.bi_level.find_long_range_shannon_masi_threshold` on an
unlabeled image (Ferreira Júnior, Mello, Ribeiro & Giraldi, 2025).
"""

from __future__ import annotations

import numpy as np

__all__ = ["uniformity_measure"]


def uniformity_measure(img: np.ndarray, threshold: int) -> float:
    """
    Uniformity measure (UM): intra-region variance quality, no ground truth needed.

        UM = 1 - 2·(σ_A² + σ_B²) / (N·(I_max − I_min)²)

    where A = {pixels ≤ threshold}, B = {pixels > threshold}, σ_A²/σ_B² are
    their intensity variances, and N is the pixel count. Higher UM means
    more uniform (lower intra-region variance) regions.

    Parameters
    ----------
    img : np.ndarray
        Grayscale pixel array, any shape.
    threshold : int
        Split point: class A = pixels ≤ threshold, class B = pixels > threshold.

    Returns
    -------
    float
        UM in ``(-inf, 1]``. ``1.0`` when a class is empty (degenerate
        split) or the image has zero intensity range (constant image).
    """
    class_a = img[img <= threshold]
    class_b = img[img > threshold]
    sigma_a_sq = float(np.var(class_a)) if class_a.size > 0 else 0.0
    sigma_b_sq = float(np.var(class_b)) if class_b.size > 0 else 0.0

    range_sq = (float(img.max()) - float(img.min())) ** 2
    denominator = img.size * range_sq
    if denominator == 0:
        return 1.0

    return 1.0 - 2.0 * (sigma_a_sq + sigma_b_sq) / denominator
