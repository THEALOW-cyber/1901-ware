"""Test image loading and demo dataset generation.

Supported real-data layout (expected from A):

    data/test/cat/0001.jpg
    data/test/cat/0002.jpg
    data/test/dog/0001.jpg
    ...

or a manifest CSV at data/test/manifest.csv with columns:
    path,label
    cat/0001.jpg,0
    dog/0001.jpg,1

Images are decoded to float32 NHWC in [0, 1] and resized to `image_size`.
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Iterator

import numpy as np
from PIL import Image

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}


def load_image(path: Path, image_size: tuple[int, int]) -> np.ndarray:
    """Load one image as float32 NHWC array in [0, 1]."""
    with Image.open(path) as img:
        img = img.convert("RGB").resize(image_size, Image.Resampling.BILINEAR)
        return np.asarray(img, dtype=np.float32) / 255.0


def _iter_class_folder(root: Path) -> Iterator[tuple[Path, int]]:
    label_map = {"cat": 0, "dog": 1}
    for class_name, label in label_map.items():
        folder = root / class_name
        if folder.is_dir():
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() in IMAGE_EXTENSIONS:
                    yield p, label


def _iter_manifest(root: Path) -> Iterator[tuple[Path, int]]:
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            yield root / row["path"], int(row["label"])


def load_test_set(
    root: Path, image_size: tuple[int, int], limit: int | None = None
) -> tuple[list[np.ndarray], list[int], list[str]]:
    """Load A's fixed test split. Returns (images, labels, ids)."""
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f"test set directory not found: {root}")
    if (root / "manifest.csv").exists():
        items = list(_iter_manifest(root))
    else:
        items = list(_iter_class_folder(root))
    if not items:
        raise RuntimeError(f"no images found under {root}")
    if limit is not None:
        items = items[:limit]

    images, labels, ids = [], [], []
    for path, label in items:
        images.append(load_image(path, image_size))
        labels.append(label)
        ids.append(path.stem)
    return images, labels, ids


def array_to_uint8(image: np.ndarray) -> np.ndarray:
    """Convert float [0, 1] image to uint8 for saving."""
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def save_image(image: np.ndarray, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array_to_uint8(image)).save(path)


def make_demo_dataset(
    n_per_class: int = 6, seed: int = 7, image_size: tuple[int, int] = (32, 32)
) -> tuple[list[np.ndarray], list[int], list[str]]:
    """Generate synthetic demo images. NOT the real cat/dog dataset.

    Images are prototype patterns plus Gaussian noise, so labels are well
    defined for the DemoClassifier and the attack has a meaningful boundary.
    """
    rng = np.random.default_rng(seed)
    from .demo_model import DemoClassifier

    protos = DemoClassifier((image_size[0], image_size[1], 3)).prototypes
    images, labels, ids = [], [], []
    for label in (0, 1):
        for i in range(n_per_class):
            noise = rng.normal(0.0, 0.05, size=protos[label].shape).astype(np.float32)
            img = np.clip(protos[label] + noise, 0.0, 1.0)
            images.append(img)
            labels.append(label)
            ids.append(f"{'cat' if label == 0 else 'dog'}_{i:03d}")
    return images, labels, ids
