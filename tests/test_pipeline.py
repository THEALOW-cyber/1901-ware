"""Self-checks for the B pipeline. Run: PYTHONPATH=. python -m pytest tests/ -q"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.boundary_attack import BoundaryAttack  # noqa: E402
from src.data_utils import make_demo_dataset  # noqa: E402
from src.demo_model import demo_predict_fn  # noqa: E402
from src.interface import validate_predict_fn  # noqa: E402
from src.metrics import distortion_metrics  # noqa: E402


def test_predict_fn_contract() -> None:
    """Demo model satisfies the A->B interface contract."""
    image = np.zeros((32, 32, 3), dtype=np.float32)
    validate_predict_fn(demo_predict_fn, image)


def test_demo_labels_are_correct() -> None:
    """Synthetic prototype images get their intended labels."""
    images, labels, _ = make_demo_dataset(n_per_class=3, seed=7)
    preds = demo_predict_fn(np.stack(images))
    assert preds.tolist() == labels


def test_attack_flips_label_and_tracks_metrics() -> None:
    """Attack changes the label and reports consistent metrics for one image."""
    images, labels, ids = make_demo_dataset(n_per_class=1, seed=7)
    image, label = images[0], labels[0]
    attack = BoundaryAttack(
        predict_fn=demo_predict_fn, max_queries=300, seed=0, target_l2_normalized=0.3
    )
    result = attack.attack(image, label, ids[0], seed_offset=0)
    assert result.success, "attack should flip the demo model's label"
    assert result.adversarial_label != label
    assert 0 < result.queries <= 300
    assert result.best_adversarial is not None
    flipped = demo_predict_fn(result.best_adversarial[np.newaxis, ...])[0]
    assert flipped != label
    m = distortion_metrics(image, result.best_adversarial)
    assert m["l2"] > 0 and m["linf"] > 0


def test_bad_predict_fn_is_rejected() -> None:
    """Interface validation rejects probability outputs."""

    def bad_fn(images: np.ndarray) -> np.ndarray:
        return np.zeros((images.shape[0], 2), dtype=np.float32)

    with pytest.raises(ValueError):
        validate_predict_fn(bad_fn, np.zeros((8, 8, 3), dtype=np.float32))
