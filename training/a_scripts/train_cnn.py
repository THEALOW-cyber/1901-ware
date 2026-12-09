
import os, json, random, argparse
import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models

def set_seed(seed):
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)

class DogsCats(Dataset):
    def __init__(self, csv, tfm):
        self.df = pd.read_csv(csv); self.tfm = tfm
    def __len__(self): return len(self.df)
    def __getitem__(self, i):
        r = self.df.iloc[i]
        img = Image.open(r["path"]).convert("RGB")
        return self.tfm(img), int(r["label"])

def build_model(pretrained=True, freeze=True):
    w = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    m = models.resnet18(weights=w)
    if freeze:
        for p in m.parameters():
            p.requires_grad = False
    m.fc = nn.Linear(m.fc.in_features, 2)   # 新头默认 requires_grad=True
    return m

@torch.no_grad()
def evaluate(model, loader, device):
    model.eval(); correct = total = 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        correct += (model(x).argmax(1) == y).sum().item()
        total += y.numel()
    return correct / max(total, 1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", default="output/splits")
    ap.add_argument("--out", default="output/runs/baseline")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--freeze", type=int, default=1, help="1=冻结骨干")
    args = ap.parse_args()

    set_seed(args.seed); os.makedirs(args.out, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    size = 224

    train_tfm = transforms.Compose([
        transforms.RandomResizedCrop(size, scale=(0.7, 1.0)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(0.2, 0.2, 0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    eval_tfm = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    tr = DogsCats(os.path.join(args.splits, "train.csv"), train_tfm)
    va = DogsCats(os.path.join(args.splits, "val.csv"), eval_tfm)
    te = DogsCats(os.path.join(args.splits, "test.csv"), eval_tfm)
    dl_tr = DataLoader(tr, batch_size=args.bs, shuffle=True, num_workers=0)
    dl_va = DataLoader(va, batch_size=args.bs, shuffle=False)
    dl_te = DataLoader(te, batch_size=args.bs, shuffle=False)

    model = build_model(pretrained=True, freeze=bool(args.freeze)).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=args.lr)
    crit = nn.CrossEntropyLoss()

    best_val = -1
    for ep in range(1, args.epochs + 1):
        model.train(); tot = 0.0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(); loss = crit(model(x), y)
            loss.backward(); opt.step()
            tot += loss.item() * y.size(0)
        va_acc = evaluate(model, dl_va, device)
        print(f"epoch {ep:02d} loss {tot/len(tr):.4f} val_acc {va_acc:.4f}")
        if va_acc > best_val:
            best_val = va_acc
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))

    model.load_state_dict(torch.load(os.path.join(args.out, "best.pt")))
    test_acc = evaluate(model, dl_te, device)
    result = {"seed": args.seed, "pretrained": True, "freeze_backbone": bool(args.freeze),
              "epochs": args.epochs, "bs": args.bs, "lr": args.lr, "img_size": size,
              "best_val_acc": best_val, "test_acc": test_acc,
              "n_train": len(tr), "n_val": len(va), "n_test": len(te)}
    json.dump(result, open(os.path.join(args.out, "metrics.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[DONE] 权重与指标 -> {args.out}/")

if __name__ == "__main__":
    main()
