
# 猫狗分类训练脚本（干净基线）
# - 默认强制使用 GPU，不可用直接报错（可用 FORCE_CPU=1 强制 CPU）
# - 训练集使用数据增强，验证/测试集不增强
# - 输出：best.pt / last.pt / metrics.json / log.txt
import os
import sys
import json
import time
import argparse

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models
import pandas as pd
from PIL import Image


# ---------------- 数据集（从 split 的 csv 读取） ----------------

class CsvImageDataset(torch.utils.data.Dataset):
    """
    从 csv(path,label) 读取图片。csv 中 path 为图片路径，label 为 0/1。
    """
    def __init__(self, csv_path, transform=None):
        self.df = pd.read_csv(csv_path)
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        img = Image.open(row["path"]).convert("RGB")
        if self.transform:
            img = self.transform(img)
        return img, int(row["label"])


# ---------------- 数据变换 ----------------

def build_transforms(img_size=224):
    # ImageNet 归一化（预训练骨干必须用）
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(img_size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize(int(img_size * 1.14)),
        transforms.CenterCrop(img_size),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])
    return train_tfm, eval_tfm


# ---------------- 模型 ----------------

def build_model(num_classes=2, freeze_backbone=True, pretrained=True):
    weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False

    # 替换分类头（新头默认 requires_grad=True）
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


# ---------------- 训练 / 评估 ----------------

def train_one_epoch(model, loader, criterion, optimizer, device):
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        optimizer.zero_grad()
        out = model(x)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        out = model(x)
        loss = criterion(out, y)
        total_loss += loss.item() * x.size(0)
        correct += (out.argmax(1) == y).sum().item()
        total += x.size(0)
    return total_loss / total, correct / total


# ---------------- 主流程 ----------------

def main():
    ap = argparse.ArgumentParser(description="猫狗分类训练（干净基线）")
    ap.add_argument("--splits", required=True, help="split.py 产物目录，含 train/val/test.csv")
    ap.add_argument("--out", required=True, help="输出目录")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--img-size", type=int, default=224)
    ap.add_argument("--freeze", action="store_true", default=True,
                    help="冻结骨干（默认 True）")
    ap.add_argument("--no-freeze", dest="freeze", action="store_false",
                    help="不冻结骨干（全量微调）")
    ap.add_argument("--patience", type=int, default=8, help="早停耐心轮数")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)

    # ---- 设备：默认强制 GPU，不可用直接报错 ----
    force_cpu = os.environ.get("FORCE_CPU", "0") == "1"
    if force_cpu:
        device = torch.device("cpu")
        print("[WARN] FORCE_CPU=1，强制使用 CPU")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError(
                "未检测到可用 CUDA，已中止。"
                "请安装 cu128 版 PyTorch；如需用 CPU，设置 FORCE_CPU=1 后重试。"
            )
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        print(f"[INFO] 使用 GPU: {torch.cuda.get_device_name(0)} | "
              f"torch={torch.__version__} | cuda={torch.version.cuda}")

    # ---- 随机种子 ----
    import random, numpy as np
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    # ---- 数据 ----
    train_tfm, eval_tfm = build_transforms(args.img_size)
    train_ds = CsvImageDataset(os.path.join(args.splits, "train.csv"), train_tfm)
    val_ds = CsvImageDataset(os.path.join(args.splits, "val.csv"), eval_tfm)
    test_ds = CsvImageDataset(os.path.join(args.splits, "test.csv"), eval_tfm)
    print(f"[INFO] train={len(train_ds)} val={len(val_ds)} test={len(test_ds)}")

    pin = device.type == "cuda"
    train_ld = DataLoader(train_ds, batch_size=args.bs, shuffle=True,
                          num_workers=0, pin_memory=pin)
    val_ld = DataLoader(val_ds, batch_size=args.bs, shuffle=False,
                        num_workers=0, pin_memory=pin)
    test_ld = DataLoader(test_ds, batch_size=args.bs, shuffle=False,
                         num_workers=0, pin_memory=pin)

    # ---- 模型 / 损失 / 优化器 ----
    model = build_model(num_classes=2, freeze_backbone=args.freeze).to(device)
    criterion = nn.CrossEntropyLoss()
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(trainable, lr=args.lr)

    # ---- 训练循环 + 早停 ----
    best_val = -1.0
    best_ep = -1
    bad = 0
    log_lines = []
    t0 = time.time()

    for ep in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_one_epoch(model, train_ld, criterion, optimizer, device)
        va_loss, va_acc = evaluate(model, val_ld, criterion, device)
        msg = (f"epoch {ep:02d} | train_loss {tr_loss:.4f} acc {tr_acc:.4f} | "
               f"val_loss {va_loss:.4f} acc {va_acc:.4f}")
        print(msg)
        log_lines.append(msg)

        if va_acc > best_val:
            best_val = va_acc
            best_ep = ep
            bad = 0
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[INFO] 早停于 epoch {ep}（best epoch={best_ep}, best_val_acc={best_val:.4f}）")
                log_lines.append(f"early stop at epoch {ep}, best={best_ep}")
                break

    torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))

    # ---- 用 best.pt 在测试集上评估 ----
    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt"), map_location=device))
    te_loss, te_acc = evaluate(model, test_ld, criterion, device)
    elapsed = time.time() - t0
    print(f"[TEST] loss {te_loss:.4f} | acc {te_acc:.4f} | 耗时 {elapsed:.1f}s")

    # ---- 保存指标与日志 ----
    metrics = {
        "seed": args.seed,
        "epochs_run": ep,
        "best_epoch": best_ep,
        "best_val_acc": round(best_val, 4),
        "test_loss": round(te_loss, 4),
        "test_acc": round(te_acc, 4),
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "batch_size": args.bs,
        "lr": args.lr,
        "freeze_backbone": args.freeze,
        "device": str(device),
        "torch": torch.__version__,
        "elapsed_sec": round(elapsed, 1),
    }
    with open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    with open(os.path.join(args.out, "log.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(log_lines) + "\n")
        f.write(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")

    print(f"[DONE] 权重: {os.path.join(args.out, 'best.pt')}")
    print(f"[DONE] 指标: {os.path.join(args.out, 'metrics.json')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
