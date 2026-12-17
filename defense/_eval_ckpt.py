"""评估任意对抗训练 checkpoint 的干净准确率 + 对抗绕过率。"""
import csv
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

_HERE = Path(__file__).resolve().parent
if _HERE.name == "defense":
    REPO = _HERE.parent
else:
    REPO = _HERE
    for _name in ("1901-ware-team", "1901-ware"):
        if (REPO / _name).is_dir():
            REPO = REPO / _name
            break
sys.path.insert(0, str(REPO))

from model.resnet18 import ResNet18  # noqa: E402
from model.model_wrapper import IMAGENET_MEAN, IMAGENET_STD  # noqa: E402
from scripts.load_adversarial_bundle import load_adversarial_bundle  # noqa: E402

CKPT = REPO / "defense" / "checkpoints" / "adv_trained.pt"


def predict(ckpt, images):
    model = ResNet18(num_classes=2)
    state = torch.load(ckpt, map_location="cpu", weights_only=True)
    # _train_adv.py 存的是 {"epoch": int, "state_dict": ...}，兼容纯 state_dict
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.eval()
    t = torch.from_numpy(np.asarray(images, np.float32)).permute(0, 3, 1, 2)
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    t = (t - mean) / std
    with torch.no_grad():
        logits = model(t)
    return logits.argmax(1).numpy()


def load_test(root):
    imgs, labels = [], []
    with (root / "manifest.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            with Image.open(root / row["path"]) as im:
                imgs.append(np.asarray(im.convert("RGB"), np.float32) / 255.0)
            labels.append(int(row["label"]))
    return np.stack(imgs), np.array(labels)


X, y = load_test(REPO / "data" / "test")
pred = predict(CKPT, X)
clean_acc = (pred == y).sum() / len(y)
print(f"clean_acc  = {clean_acc:.4f}  ({int((pred == y).sum())}/{len(y)})")

ids, clean, adv, y_true, y_target = load_adversarial_bundle()
adv_pred = predict(CKPT, adv)
bypass = (adv_pred == y_target).sum() / len(y_target)
print(f"bypass     = {bypass:.4f}  ({int((adv_pred == y_target).sum())}/{len(y_target)})")

dog = y_true == 1
dodge_bypass = (adv_pred[dog] == y_target[dog]).sum() / dog.sum()
print(f"dodge_bypass = {dodge_bypass:.4f}  ({int((adv_pred[dog] == y_target[dog]).sum())}/{int(dog.sum())})")
