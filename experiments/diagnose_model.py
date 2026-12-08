"""Diagnose A's model accuracy across train/val/test splits.

Run from the repository root:
    PYTHONPATH=. python experiments/diagnose_model.py

Reads the split CSVs from splits/ and images from data/train/, matching by MD5.
Shows per-split accuracy and (for test) per-image softmax probabilities, to
verify the low test accuracy is a real model property rather than a bug.
"""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import csv, hashlib
import numpy as np
from PIL import Image
import torch
from model.resnet18 import ResNet18

BASE = ROOT                       # splits/*.csv
TRAIN = ROOT / 'data/train'       # source images matched by MD5
md5_to_path = {hashlib.md5(p.read_bytes()).hexdigest(): p for p in TRAIN.rglob('*.jpg')}

model = ResNet18(2)
model.load_state_dict(torch.load(ROOT / 'weights/best.pt', map_location='cpu', weights_only=True))
model.eval()


def predict(p):
    arr = np.asarray(Image.open(p).convert('RGB').resize((128, 128), Image.Resampling.BILINEAR), np.float32) / 255.0
    t = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)
    t = (t - 0.5) / 0.5
    with torch.no_grad():
        out = model(t)
    prob = torch.softmax(out, 1)[0].numpy()
    return int(out.argmax(1).item()), prob


for split in ['train', 'val', 'test']:
    rows = list(csv.DictReader(open(BASE / 'splits' / f'{split}.csv', encoding='utf-8')))
    preds = []
    print(f'=== {split} ({len(rows)} 张) ===')
    for r in rows:
        p = md5_to_path.get(r['md5'])
        if p is None:
            continue
        pred, prob = predict(p)
        preds.append((pred, int(r['label']), p.name, prob))
    correct = sum(1 for pr, lb, _, _ in preds if pr == lb)
    n_cat_pred = sum(1 for pr, _, _, _ in preds if pr == 0)
    n_dog_pred = sum(1 for pr, _, _, _ in preds if pr == 1)
    print(f'  准确率 {correct}/{len(preds)} = {correct/len(preds):.3f}  预测分布: 猫{n_cat_pred} 狗{n_dog_pred}')
    if split == 'test':
        for pr, lb, name, prob in preds:
            print(f'    {name}: 真实={lb} 预测={pr} P(cat)={prob[0]:.3f} P(dog)={prob[1]:.3f} {"OK" if pr==lb else "XX"}')
