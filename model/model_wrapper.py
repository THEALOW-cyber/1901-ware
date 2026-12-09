"""Hard-label predictor for A's retrained ResNet-18 (weights/best.pt).

This is the A->B interface implementation.  It satisfies the contract in
docs/interface_contract.md:

    predict_fn(images) -> integer hard labels
    images : float32 NHWC array in [0, 1]

Model details (from A's final training code, training/a_scripts/train_cnn.py):
    Architecture : torchvision ResNet-18, 2-class fc head
    Checkpoint   : weights/best.pt  (state_dict, 122 keys, A's runs/baseline_ft)
    Training     : ImageNet-pretrained backbone (frozen) + trained fc head,
                   1438 train / 308 val / 307 test, seed 42
    Image size   : 224 x 224
    Normalization: ImageNet mean/std  ([0.485,0.456,0.406]/[0.229,0.224,0.225])
                   applied AFTER mapping the [0,1] input into the tensor.

    IMPORTANT: A's eval pipeline is Resize(255) -> CenterCrop(224) -> Normalize.
    The resize/crop is applied OFFLINE when exporting data/test/ (PNG, lossless),
    so the arrays reaching predict_fn are already the exact 224x224 model inputs.
    This predictor therefore does only NHWC->NCHW + normalization: applying a
    second resize here would corrupt the adversarial perturbation.  Verified to
    reproduce test_acc = 301/307 = 0.9805 on the 307-image test split.

Reported metrics (runs/baseline/metrics.json):
    seed=42, freeze_backbone=True, best_val_acc=0.9968, test_acc=0.9805
    (earlier small 54-image subset and 0.5 baseline are archived under
     archive/subset_54/ and archive/baseline_0.5/)
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .resnet18 import ResNet18

REPO_ROOT = Path(__file__).resolve().parent.parent
WEIGHTS_PATH = REPO_ROOT / "weights" / "best.pt"

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
IMG_SIZE = 224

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
        images: np.ndarray of shape (N, 224, 224, 3), float32, values in [0, 1].

    Returns:
        np.ndarray of shape (N,) with integer labels (0=cat, 1=dog).
    """
    images = np.asarray(images, dtype=np.float32)
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected (N, H, W, 3), got {images.shape}")

    # Resize if needed (attack images are already 224x224 from config).
    if images.shape[1:3] != (IMG_SIZE, IMG_SIZE):
        from PIL import Image

        resized = []
        for img in images:
            pil = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
            pil = pil.resize((IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR)
            resized.append(np.asarray(pil, dtype=np.float32) / 255.0)
        images = np.stack(resized)

    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std

    with torch.no_grad():
        logits = _get_model()(tensor)
    return logits.argmax(dim=1).numpy().astype(np.int64)
