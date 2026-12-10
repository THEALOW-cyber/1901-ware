"""C 的对抗训练（PGD 微调）防御脚本。

在 A 交付的 ResNet-18（weights/best.pt）基础上，用 PGD 生成对抗样本再微调，
是四组防御中唯一会改变模型权重的防御。按交接说明，默认只解冻最后一层 fc
（与 A 冻结骨干的设置一致）；可用 --no-freeze 全量微调。

安全约定：
  * 本脚本的 checkpoint 只写到 defense/checkpoints/，**绝不覆盖 weights/best.pt**。
  * 默认 --smoke 只做 1 个 PGD 步 + 1 个优化步，验证可运行，不保存权重。

用法（repo 根目录）：
  # 冒烟自检（推荐，快速验证可运行）
  py -3.13 defense/adversarial_training.py --smoke
  # 完整微调（CPU 上会很慢，请谨慎）
  py -3.13 defense/adversarial_training.py --epochs 5 --eps 0.031 --alpha 0.0078 --pgd-steps 7
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from model.resnet18 import ResNet18  # noqa: E402

WEIGHTS_PATH = REPO_ROOT / "weights" / "best.pt"
CKPT_DIR = REPO_ROOT / "defense" / "checkpoints"
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def normalize(x: torch.Tensor) -> torch.Tensor:
    """[0,1] NCHW -> ImageNet 归一化。"""
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def pgd_attack(model, x, y, eps, alpha, steps):
    """untargeted PGD（L∞）在 [0,1] 像素空间。返回对抗样本 x_adv。"""
    x_adv = x.clone().detach()
    for _ in range(steps):
        x_adv = x_adv.detach().clone().requires_grad_(True)
        logits = model(normalize(x_adv))
        loss = F.cross_entropy(logits, y)
        grad = torch.autograd.grad(loss, x_adv)[0]
        x_adv = x_adv.detach() + alpha * grad.sign()
        delta = torch.clamp(x_adv - x, -eps, eps)
        x_adv = torch.clamp(x + delta, 0.0, 1.0)
    return x_adv.detach()


def build_model(freeze_backbone: bool = True) -> ResNet18:
    model = ResNet18(num_classes=2)
    state = torch.load(WEIGHTS_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    if freeze_backbone:
        for name, p in model.named_parameters():
            p.requires_grad = name.startswith("fc.")
    return model


class TrainDataset(torch.utils.data.Dataset):
    """从 data/train/manifest.csv 读取（utf-8-sig，路径相对 data/train）。"""

    def __init__(self, root: Path, limit: int | None = None):
        self.items = []
        with (root / "manifest.csv").open(newline="", encoding="utf-8-sig") as f:
            for row in csv.DictReader(f):
                self.items.append((root / row["path"], int(row["label"])))
        if limit is not None:
            self.items = self.items[:limit]

    def __len__(self):
        return len(self.items)

    def __getitem__(self, idx):
        path, label = self.items[idx]
        with Image.open(path) as im:
            im = im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
            im = im.crop((16, 16, 240, 240))  # center crop 224
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return x, label


def main() -> int:
    ap = argparse.ArgumentParser(description="PGD 对抗训练（C 防御）")
    ap.add_argument("--smoke", action="store_true", help="冒烟自检：1 PGD 步 + 1 优化步，不保存")
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps", type=float, default=0.031, help="PGD L∞ 预算（默认 8/255≈0.031）")
    ap.add_argument("--alpha", type=float, default=0.0078, help="PGD 步长（默认 2/255≈0.0078）")
    ap.add_argument("--pgd-steps", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None, help="最多用多少张训练图（None=全部）")
    ap.add_argument("--freeze", dest="freeze", action="store_true", default=True)
    ap.add_argument("--no-freeze", dest="freeze", action="store_false")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device={device} torch={torch.__version__}")

    model = build_model(freeze_backbone=args.freeze).to(device)
    model.train()
    trainable = [p for p in model.parameters() if p.requires_grad]
    n_trainable = sum(p.numel() for p in trainable)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[INFO] 可训练参数 {n_trainable}/{n_total} "
          f"({'只解冻fc' if args.freeze else '全量微调'})")

    limit = args.limit if args.limit is not None else (4 if args.smoke else None)
    ds = TrainDataset(REPO_ROOT / "data" / "train", limit=limit)
    print(f"[INFO] 数据集样本数 = {len(ds)}")

    opt = torch.optim.Adam(trainable, lr=args.lr)

    def run_one_batch(x, y):
        x, y = x.to(device), y.to(device)
        x_adv = pgd_attack(model, x, y, args.eps, args.alpha,
                           1 if args.smoke else args.pgd_steps)
        opt.zero_grad()
        out = model(normalize(x_adv))
        loss = F.cross_entropy(out, y)
        loss.backward()
        opt.step()
        return loss.item(), x_adv

    if args.smoke:
        # 冒烟自检：取一批，跑 1 个 PGD 步 + 1 个优化步，验证梯度流动
        x, y = ds[0]
        batch_x = x.unsqueeze(0)
        batch_y = torch.tensor([y])
        loss, x_adv = run_one_batch(batch_x, batch_y)
        grad_ok = model.fc.weight.grad is not None
        print(f"[SMOKE] loss={loss:.4f}  x_adv range=[{x_adv.min():.4f},{x_adv.max():.4f}] "
              f"fc.weight.grad={'已计算' if grad_ok else '为 None'}")
        print(f"[SMOKE] PGD+反向+优化步 {'通过' if grad_ok else '失败'}")
        return 0 if grad_ok else 1

    # 完整训练（未在本轮执行）
    loader = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        tot, cnt = 0.0, 0
        for x, y in loader:
            loss, _ = run_one_batch(x, y)
            tot += loss * x.size(0)
            cnt += x.size(0)
        print(f"[epoch {ep}/{args.epochs}] avg_loss={tot / cnt:.4f}")
    out = CKPT_DIR / "adv_trained.pt"
    torch.save(model.state_dict(), out)
    print(f"[DONE] 已保存对抗训练 checkpoint -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
