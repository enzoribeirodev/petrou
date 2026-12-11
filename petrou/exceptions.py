"""
petrou.exceptions
=================
Semantic exception hierarchy. Every petrou error inherits from ``PetrouError``,
so callers can ``except PetrouError`` to catch everything, or catch a specific
subclass to handle individual failure modes.
"""

__all__ = [
    "PetrouError",
    "InvalidSearchSpaceError",
    "EmptyHistogramError",
    "InvalidImageError",
    "InvalidImageShapeError",
    "DegenerateRegionError",
    "OptimizationError",
    "IncompatibleStrategyError",
]


class PetrouError(Exception):
    """Base class for all petrou errors."""


class InvalidSearchSpaceError(PetrouError, ValueError):
    """Malformed SearchSpace variable (wrong type string, lo >= hi, step <= 0, missing key)."""


class EmptyHistogramError(PetrouError, ValueError):
    """Image region contains no pixels — histogram sums to zero."""


class InvalidImageError(PetrouError, ValueError):
    """Image pixel values are unusable: non-finite, outside ``[0, 255]``, or apparently normalised to ``[0, 1]``."""


class InvalidImageShapeError(InvalidImageError):
    """Image region has the wrong number of dimensions for the requested criterion."""


class DegenerateRegionError(PetrouError, ValueError):
    """Image region has fewer than two grey levels inside ``search_range`` — no split exists.

    The multi-level engine catches this to stop splitting a region that is already a single class.
    """


class OptimizationError(PetrouError, RuntimeError):
    """Objective function raised an exception during optimization."""


class IncompatibleStrategyError(PetrouError, ValueError):
    """Logically invalid combination of strategies or parameters."""
