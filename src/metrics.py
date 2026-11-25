"""Distortion metrics for adversarial examples.

All images are float32 arrays in [0, 1], NHWC.  Metrics are computed on the
difference adv - original, before any rounding to 8-bit.
"""

from __future__ import annotations

import numpy as np


def l2_norm(diff: np.ndarray) -> float:
    """Euclidean (L2) norm of the perturbation."""
    return float(np.sqrt(np.sum(np.square(diff, dtype=np.float64))))


def normalized_l2(diff: np.ndarray) -> float:
    """L2 norm divided by sqrt(number of pixels * channels).

    This makes the value comparable across image resolutions.  A value of 0.1
    means the average per-pixel-channel perturbation is about 0.1 in [0, 1].
    """
    return l2_norm(diff) / float(np.sqrt(diff.size))


def linf_norm(diff: np.ndarray) -> float:
    """Maximum absolute change to any single pixel channel (L_inf)."""
    return float(np.max(np.abs(diff)))


def l0_count(diff: np.ndarray, threshold: float = 1e-6) -> int:
    """Number of pixel channels whose value changed by more than threshold."""
    return int(np.count_nonzero(np.abs(diff) > threshold))


def distortion_metrics(original: np.ndarray, adversarial: np.ndarray) -> dict:
    """Return all distortion metrics for one (original, adversarial) pair."""
    diff = np.asarray(adversarial, dtype=np.float32) - np.asarray(
        original, dtype=np.float32
    )
    return {
        "l2": l2_norm(diff),
        "l2_normalized": normalized_l2(diff),
        "linf": linf_norm(diff),
        "l0": l0_count(diff),
    }
