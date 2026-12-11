"""Shared fixtures: small, seeded synthetic images with a known structure."""

from __future__ import annotations

import numpy as np
import pytest


@pytest.fixture
def rng() -> np.random.Generator:
    return np.random.default_rng(12345)


@pytest.fixture
def bimodal_img(rng) -> np.ndarray:
    """Two Gaussian modes at 70 and 180 (60/40 split), uint8, shape (250, 400).

    Every sensible bi-level criterion must put its threshold between the modes.
    """
    dark = rng.normal(70, 15, 60_000)
    bright = rng.normal(180, 20, 40_000)
    pixels = np.concatenate([dark, bright])
    rng.shuffle(pixels)
    return pixels.clip(0, 255).astype(np.uint8).reshape(250, 400)


@pytest.fixture
def bimodal_hist(bimodal_img) -> np.ndarray:
    hist, _ = np.histogram(bimodal_img, bins=256, range=(0, 256))
    return hist


@pytest.fixture
def square_img() -> np.ndarray:
    """Bright square (200) on a dark background (50) — a perfectly separable image."""
    img = np.full((64, 64), 50, dtype=np.uint8)
    img[16:48, 16:48] = 200
    return img
