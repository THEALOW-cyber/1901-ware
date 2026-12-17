"""可恢复的对抗训练：每个 epoch 自动保存，支持 --resume 继续训练。

不改动 defense/adversarial_training.py（交付脚本），仅用于真实训练。
checkpoint 存 dict {epoch, state_dict} 到 defense/checkpoints/adv_trained.pt。
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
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

WEIGHTS = REPO / "weights" / "best.pt"
CKPT = REPO / "defense" / "checkpoints" / "adv_trained.pt"
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def normalize(x):
    m = torch.tensor(MEAN).view(1, 3, 1, 1)
    s = torch.tensor(STD).view(1, 3, 1, 1)
    return (x - m) / s


def pgd(model, x, y, eps, alpha, steps):
    xa = x.clone().detach()
    for _ in range(steps):
        xa = xa.detach().clone().requires_grad_(True)
        loss = F.cross_entropy(model(normalize(xa)), y)
        g = torch.autograd.grad(loss, xa)[0]
        xa = xa.detach() + alpha * g.sign()
        xa = torch.clamp(x + torch.clamp(xa - x, -eps, eps), 0.0, 1.0)
    return xa.detach()


class DS(torch.utils.data.Dataset):
    def __init__(self, root):
        self.items = []
        with (root / "manifest.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                self.items.append((root / row["path"], int(row["label"])))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        p, l = self.items[i]
        with Image.open(p) as im:
            im = im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            im = im.crop((16, 16, 240, 240))
        return torch.from_numpy(np.asarray(im, np.float32) / 255).permute(2, 0, 1), l


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps", type=float, default=0.4)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--pgd-steps", type=int, default=7)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    model = ResNet18(num_classes=2)
    start_epoch = 0
    if args.resume and CKPT.exists():
        ck = torch.load(CKPT, map_location="cpu", weights_only=True)
        if isinstance(ck, dict) and "state_dict" in ck:
            model.load_state_dict(ck["state_dict"])
            start_epoch = ck["epoch"]
        else:
            model.load_state_dict(ck)
        print(f"[resume] from epoch {start_epoch}", flush=True)
    else:
        model.load_state_dict(torch.load(WEIGHTS, map_location="cpu", weights_only=True))
        print("[init] from weights/best.pt", flush=True)

    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("fc.")
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    ds = DS(REPO / "data" / "train")
    loader = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True)
    CKPT.parent.mkdir(parents=True, exist_ok=True)

    for ep in range(start_epoch + 1, args.epochs + 1):
        model.train()
        tot, cnt = 0.0, 0
        for x, y in loader:
            xa = pgd(model, x, y, args.eps, args.alpha, args.pgd_steps)
            opt.zero_grad()
            loss = F.cross_entropy(model(normalize(xa)), y)
            loss.backward()
            opt.step()
            tot += loss.item() * x.size(0)
            cnt += x.size(0)
        avg = tot / cnt
        torch.save({"epoch": ep, "state_dict": model.state_dict()}, CKPT)
        print(f"[epoch {ep}/{args.epochs}] avg_loss={avg:.4f}  [saved]", flush=True)

    print(f"[DONE] trained through epoch {args.epochs}", flush=True)


if __name__ == "__main__":
    main()
