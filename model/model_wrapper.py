"""Hard-label predictor for A's trained ResNet-18 (weights/best.pt).

This is the A->B interface implementation.  It satisfies the contract in
docs/interface_contract.md:

    predict_fn(images) -> integer hard labels
    images : float32 NHWC array in [0, 1]

Model details (recovered from the checkpoint, since A delivered weights but
no training code):
    Architecture : torchvision-style ResNet-18, 2-class fc head
    Checkpoint   : weights/best.pt  (state_dict, 122 keys)
    Image size   : 128 x 128  (from runs/baseline/metrics.json)
    Normalization: (x - 0.5) / 0.5, i.e. map [0,1] -> [-1,1].
                   This was verified by reproducing A's reported
                   best_val_acc = 0.875 on the val split.

Reported metrics (runs/baseline/metrics.json):
    seed=42, epochs=30, batch=16, lr=0.001
    best_val_acc = 0.875
    test_acc     = 0.500   <- NOTE: only random level on the 8-image test set.
                             Independently reproduced; see docs/NOTES_test_acc.md.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .resnet18 import ResNet18

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = REPO_ROOT / "weights" / "best.pt"

_model: ResNet18 | None = None


def _get_model() -> ResNet18:
    global _model
    if _model is None:
        model = ResNet18(num_classes=2)
        state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.eval()
        _model = model
    return _model


def predict_fn(images: np.ndarray) -> np.ndarray:
    """Return hard labels for a batch of NHWC float32 [0,1] images.

    Args:
        images: np.ndarray of shape (N, 128, 128, 3), float32, values in [0, 1].

    Returns:
        np.ndarray of shape (N,) with integer labels (0=cat, 1=dog).
    """
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected (N, H, W, 3), got {images.shape}")

    # Resize if needed (attack images are already 128x128 from config).
    if images.shape[1:3] != (128, 128):
        from PIL import Image

        resized = []
        for img in images:
            pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
            pil = pil.resize((128, 128), Image.Resampling.BILINEAR)
            resized.append(np.asarray(pil, dtype=np.float32) / 255.0)
        images = np.stack(resized)

    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    tensor = (tensor - 0.5) / 0.5  # [0,1] -> [-1,1], matches A's training

    with torch.no_grad():
        logits = _get_model()(tensor)
    return logits.argmax(dim=1).numpy().astype(np.int64)
