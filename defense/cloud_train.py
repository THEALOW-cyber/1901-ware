"""云平台对抗训练脚本（C 防御，PGD 微调，单文件自包含）。

适配宽恒云 AI 平台的「模型训练」任务：
  * 纯 PyTorch，不依赖 torchvision（ResNet18 内联）。
  * 数据目录 / 预训练权重 / 输出路径都可用命令行参数覆盖，默认相对路径。
  * 自动检测 GPU（cuda），只解冻最后一层 fc。

用法（在挂载了数据和权重的环境里）：
  python cloud_train.py --data-dir ./data/train --weights ./weights/best.pt \
      --out ./output/adv_trained.pt --epochs 10 --eps 0.4 --alpha 0.1 --pgd-steps 7

默认参数即适配 B 攻击扰动 ~0.405 的对抗训练；不带任何参数也能跑。
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------- ResNet18（内联，与 model/resnet18.py 一致） ----------
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class ResNet18(nn.Module):
    def __init__(self, num_classes=2):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, num_classes)
    def _make_layer(self, planes, blocks, stride):
        ds = None
        if stride != 1 or self.inplanes != planes:
            ds = nn.Sequential(
                nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes))
        layers = [BasicBlock(self.inplanes, planes, stride, ds)]
        self.inplanes = planes
        for _ in range(1, blocks):
            layers.append(BasicBlock(self.inplanes, planes))
        return nn.Sequential(*layers)
    def forward(self, x):
        x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        return self.fc(self.avgpool(x).view(x.size(0), -1))


def normalize(x):
    mean = torch.tensor(IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return (x - mean) / std


def pgd_attack(model, x, y, eps, alpha, steps):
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


class TrainDataset(torch.utils.data.Dataset):
    """从 data_dir/manifest.csv 读取（utf-8-sig，path 相对 data_dir）。"""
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
            im = im.crop((16, 16, 240, 240))
        x = torch.from_numpy(np.asarray(im, dtype=np.float32) / 255.0).permute(2, 0, 1)
        return x, label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="./data/train")
    ap.add_argument("--weights", default="./weights/best.pt")
    ap.add_argument("--out", default="./output/adv_trained.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--bs", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--eps", type=float, default=0.4)
    ap.add_argument("--alpha", type=float, default=0.1)
    ap.add_argument("--pgd-steps", type=int, default=7)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[INFO] device={device} torch={torch.__version__} "
          f"cuda={torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'N/A'}",
          flush=True)

    model = ResNet18(num_classes=2)
    state = torch.load(args.weights, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    for name, p in model.named_parameters():
        p.requires_grad = name.startswith("fc.")
    model = model.to(device)
    model.train()

    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"[INFO] 可训练参数 {n_train}/{n_total}（只解冻 fc）", flush=True)

    ds = TrainDataset(Path(args.data_dir), limit=args.limit)
    print(f"[INFO] 训练样本数 = {len(ds)}", flush=True)

    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    loader = torch.utils.data.DataLoader(ds, batch_size=args.bs, shuffle=True)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, args.epochs + 1):
        tot, cnt = 0.0, 0
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            x_adv = pgd_attack(model, x, y, args.eps, args.alpha, args.pgd_steps)
            opt.zero_grad()
            loss = F.cross_entropy(model(normalize(x_adv)), y)
            loss.backward()
            opt.step()
            tot += loss.item() * x.size(0)
            cnt += x.size(0)
        print(f"[epoch {ep}/{args.epochs}] avg_loss={tot / cnt:.4f}", flush=True)
        torch.save(model.state_dict(), args.out)

    print(f"[DONE] 已保存 checkpoint -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
