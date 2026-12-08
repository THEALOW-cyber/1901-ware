"""Retrain the cat/dog baseline with transfer learning (for A).

Why this exists
---------------
The original baseline (weights/best.pt, test_acc=0.5) was trained from scratch
on only 38 training images with a ResNet-18 (~11M parameters). That is far too
few images for that capacity, which produced a model that fails to generalise.

This script keeps A's exact split (splits/*.csv, seed 42) but improves the
training recipe with standard small-data techniques:

  1. ImageNet-pretrained ResNet-18 backbone (transfer learning).
  2. Data augmentation (flip / rotate / affine / colour jitter).
  3. Phase 1: train only the classification head; Phase 2: fine-tune all layers
     with a smaller learning rate.
  4. Model selection by validation accuracy; final test accuracy reported once.

It is written to be a drop-in replacement for A's missing training code: it
writes a checkpoint and metrics.json in the SAME format as runs/baseline/, so
B's attack pipeline and C's defence pipeline need no code changes -- only
point them at the new checkpoint.

Usage (run from the repository root):
    PYTHONPATH=. python training/train_baseline.py

Outputs:
    runs/retrained/best.pt         checkpoint (state_dict, standard ResNet-18)
    runs/retrained/metrics.json    same field names as runs/baseline/metrics.json
    runs/retrained/history.json    per-epoch train/val accuracy and loss

NOTE: this file is a TRAINING RECIPE for A. Running it is A's responsibility,
so that the final model (and the ability to explain how it was trained) stays
with the person who owns the A module.
"""

from __future__ import annotations

import csv
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

ROOT = Path(__file__).resolve().parent.parent
SPLITS = ROOT / "splits"
IMAGE_POOL = ROOT / "data/train"
OUT = ROOT / "runs/retrained"

SEED = 42
IMG_SIZE = 128
BATCH_SIZE = 16
EPOCHS_HEAD = 8          # phase 1: freeze backbone, train head only
EPOCHS_FINETUNE = 12     # phase 2: fine-tune whole network
LR_HEAD = 1e-3
LR_FINETUNE = 1e-4
WEIGHT_DECAY = 1e-4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_md5_index() -> dict[str, Path]:
    """Map MD5 -> image path, matching the split CSVs (which carry md5)."""
    return {
        hashlib.md5(p.read_bytes()).hexdigest(): p
        for p in IMAGE_POOL.rglob("*.jpg")
    }


class CatDogDataset(Dataset):
    def __init__(self, rows: list[dict], md5_index: dict[str, Path], tfm) -> None:
        self.samples = []
        for r in rows:
            p = md5_index.get(r["md5"])
            if p is not None:
                self.samples.append((p, int(r["label"])))
        self.tfm = tfm

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.tfm(img), label


def make_transforms(train: bool):
    # ImageNet normalisation (the pretrained backbone expects this).
    norm = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    if train:
        return transforms.Compose([
            transforms.Resize((IMG_SIZE, IMG_SIZE)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(15),
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
            transforms.ToTensor(),
            norm,
        ])
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        norm,
    ])


def load_split(name: str) -> list[dict]:
    with open(SPLITS / f"{name}.csv", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def build_model() -> nn.Module:
    weights = models.ResNet18_Weights.IMAGENET1K_V1
    model = models.resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, 2)
    return model


@torch.no_grad()
def accuracy(model, loader, device) -> float:
    model.eval()
    correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        pred = model(x).argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return correct / total if total else 0.0


def run_epoch(model, loader, optim, criterion, device) -> tuple[float, float]:
    model.train()
    loss_sum, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optim.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optim.step()
        loss_sum += loss.item() * y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += y.size(0)
    return loss_sum / total, correct / total


def main() -> None:
    set_seed(SEED)
    device = torch.device("cpu")
    OUT.mkdir(parents=True, exist_ok=True)

    md5_index = build_md5_index()
    train_rows, val_rows, test_rows = load_split("train"), load_split("val"), load_split("test")

    train_ds = CatDogDataset(train_rows, md5_index, make_transforms(train=True))
    val_ds = CatDogDataset(val_rows, md5_index, make_transforms(train=False))
    test_ds = CatDogDataset(test_rows, md5_index, make_transforms(train=False))

    g = torch.Generator().manual_seed(SEED)
    train_loader = DataLoader(train_ds, BATCH_SIZE, shuffle=True, generator=g)
    val_loader = DataLoader(val_ds, BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_ds, BATCH_SIZE, shuffle=False)

    print(f"images: train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    model = build_model().to(device)
    criterion = nn.CrossEntropyLoss()
    history: list[dict] = []

    # Phase 1: freeze backbone, train head.
    for p in model.parameters():
        p.requires_grad = False
    for p in model.fc.parameters():
        p.requires_grad = True
    optim = torch.optim.Adam(model.fc.parameters(), lr=LR_HEAD, weight_decay=WEIGHT_DECAY)
    for ep in range(1, EPOCHS_HEAD + 1):
        loss, tr_acc = run_epoch(model, train_loader, optim, criterion, device)
        va_acc = accuracy(model, val_loader, device)
        history.append({"phase": "head", "epoch": ep, "loss": loss, "train_acc": tr_acc, "val_acc": va_acc})
        print(f"[head {ep:02d}/{EPOCHS_HEAD}] loss={loss:.4f} train={tr_acc:.3f} val={va_acc:.3f}")

    # Phase 2: fine-tune all layers at a lower LR.
    for p in model.parameters():
        p.requires_grad = True
    optim = torch.optim.Adam(model.parameters(), lr=LR_FINETUNE, weight_decay=WEIGHT_DECAY)
    best_val, best_state = -1.0, None
    for ep in range(1, EPOCHS_FINETUNE + 1):
        loss, tr_acc = run_epoch(model, train_loader, optim, criterion, device)
        va_acc = accuracy(model, val_loader, device)
        history.append({"phase": "finetune", "epoch": ep, "loss": loss, "train_acc": tr_acc, "val_acc": va_acc})
        print(f"[ft   {ep:02d}/{EPOCHS_FINETUNE}] loss={loss:.4f} train={tr_acc:.3f} val={va_acc:.3f}")
        if va_acc > best_val:
            best_val = va_acc
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is None:
        best_state = model.state_dict()
    torch.save(best_state, OUT / "best.pt")

    model.load_state_dict(best_state)
    test_acc = accuracy(model, test_loader, device)
    metrics = {
        "seed": SEED,
        "epochs": EPOCHS_HEAD + EPOCHS_FINETUNE,
        "batch_size": BATCH_SIZE,
        "lr": LR_HEAD,
        "img_size": IMG_SIZE,
        "best_val_acc": best_val,
        "test_acc": test_acc,
        "n_train": len(train_ds),
        "n_val": len(val_ds),
        "n_test": len(test_ds),
        "method": "imagenet_pretrained_resnet18_finetune",
    }
    with open(OUT / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)
    with open(OUT / "history.json", "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)

    print(f"\nbest_val_acc={best_val:.3f}  test_acc={test_acc:.3f}")
    print(f"saved -> {OUT / 'best.pt'}")


if __name__ == "__main__":
    main()
