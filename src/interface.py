"""Prediction interface contract between A (model) and B (attack).

This is the ONLY thing B needs from A.  It is deliberately framework agnostic:
A may use PyTorch, TensorFlow, or anything else, as long as they expose a
callable with the signature below.

Contract
--------
predict_fn(images) -> labels

    images : np.ndarray, shape (N, H, W, C), dtype float32, values in [0, 1]
             (NHWC layout, same as a decoded image, NOT NCHW)
    labels : np.ndarray, shape (N,), dtype integer
             hard labels only (argmax), NO confidence scores / logits.

The attack is "label-only" (a.k.a. decision-based): it never reads anything
except the discrete class label.  Do not return probabilities from predict_fn;
if A's model outputs a softmax, A must take argmax before returning.

Why NHWC + float32 [0, 1]?
    It matches Pillow/NumPy image convention, so no extra conversion is needed
    in the attack loop, and every perturbation is applied in the same space the
    image is saved in.
"""

from __future__ import annotations

import importlib
from typing import Callable, Protocol

import numpy as np


class PredictFn(Protocol):
    """Structural type for A's hard-label predictor."""

    def __call__(self, images: np.ndarray) -> np.ndarray:
        ...


def validate_predict_fn(predict_fn: PredictFn, image: np.ndarray) -> None:
    """Check that a predictor satisfies the contract. Raises ValueError if not."""
    batch = np.stack([image, image]).astype(np.float32)
    labels = np.asarray(predict_fn(batch))
    if labels.shape != (2,):
        raise ValueError(
            f"predict_fn must return one label per image, got shape {labels.shape}"
        )
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(
            f"predict_fn must return integer labels (hard labels), got {labels.dtype}"
        )
    if np.any(labels[0] != labels[1]):
        raise ValueError("predict_fn is not deterministic on identical inputs")


def load_predict_fn(spec: str) -> PredictFn:
    """Load a predictor from a dotted path, e.g. 'src.demo_model:DemoClassifier'.

    For A: replace the default in configs/attack_config.json with the dotted
    path to your own wrapper, e.g. 'my_model:load_model'.  The object returned
    by the referenced callable must satisfy the PredictFn contract above.

    Args:
        spec: "module.path:attribute" string.

    Returns:
        A callable predict_fn.
    """
    if ":" not in spec:
        raise ValueError("predict_fn spec must be 'module.path:attribute'")
    module_path, attr_path = spec.split(":", 1)
    module = importlib.import_module(module_path)
    obj: object = module
    for part in attr_path.split("."):
        obj = getattr(obj, part)
    if not callable(obj):
        raise TypeError(f"{spec} is not callable")
    return obj  # type: ignore[return-value]
