"""核对 B 的交接信息（供 C 复现前验证）。

只读操作：加载 bundle、模型权重、data/test 测试集，不修改任何现有文件。
运行（在 repo 根目录）：
    py -3.13 defense/verify_baseline.py
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.load_adversarial_bundle import load_adversarial_bundle  # noqa: E402
from model.model_wrapper import predict_fn  # noqa: E402


def load_test_set(root: Path):
    """按 manifest.csv 顺序读 data/test 的 307 张图（PNG，已 224x224）。"""
    root = Path(root)
    images, labels, ids, sizes = [], [], [], set()
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = root / row["path"]
            with Image.open(p) as im:
                im = im.convert("RGB")
                sizes.add(im.size)
                arr = np.asarray(im, dtype=np.float32) / 255.0
            images.append(arr)
            labels.append(int(row["label"]))
            ids.append(Path(row["path"]).stem)
    return np.stack(images), np.array(labels), np.array(ids), sizes


def main() -> None:
    print("=" * 70)
    print("1) 对抗样本 bundle 核对")
    ids, clean, adv, y_true, y_target = load_adversarial_bundle()
    print(f"  N={len(ids)}  clean={clean.shape} {clean.dtype} "
          f"range=[{clean.min():.3f},{clean.max():.3f}]")
    print(f"  adv={adv.shape} range=[{adv.min():.3f},{adv.max():.3f}]")
    print(f"  y_true: dog={(y_true == 1).sum()}, cat={(y_true == 0).sum()}")
    print(f"  dodging 子集(狗图 y_true==1): {(y_true == 1).sum()}")
    dog_mask = y_true == 1
    print(f"  狗图 y_target 全为0(cat)吗? {bool((y_target[dog_mask] == 0).all())}")
    print(f"  猫图 y_target 全为1(dog)吗? {bool((y_target[~dog_mask] == 1).all())}")

    print("=" * 70)
    print("2) 模型对 bundle 的预测核对")
    clean_pred = predict_fn(clean)
    adv_pred = predict_fn(adv)
    clean_correct = (clean_pred == y_true).sum()
    print(f"  clean 预测正确(==y_true): {clean_correct}/{len(ids)} = "
          f"{clean_correct / len(ids):.4f}")
    adv_matches_target = (adv_pred == y_target).sum()
    print(f"  adv 预测==y_target(攻击成功): {adv_matches_target}/{len(ids)} = "
          f"{adv_matches_target / len(ids):.4f}")
    dodging_adv_target = (adv_pred[dog_mask] == y_target[dog_mask]).sum()
    print(f"  dodging(狗图) adv==target: {dodging_adv_target}/{dog_mask.sum()}")
    # 无防御下的绕过率（应接近 100%）
    print(f"  无防御绕过率(adv仍判成y_target): {adv_matches_target / len(ids):.4f}")

    print("=" * 70)
    print("3) 全量测试集 test_acc 核对（307 张）")
    X, y, test_ids, sizes = load_test_set(REPO_ROOT / "data" / "test")
    print(f"  test set: N={len(y)}, dog={(y == 1).sum()}, cat={(y == 0).sum()}")
    print(f"  图像尺寸集合: {sizes}")
    test_pred = predict_fn(X)
    acc = (test_pred == y).sum() / len(y)
    print(f"  test_acc = {acc:.4f} ({int((test_pred == y).sum())}/{len(y)})")
    wrong = test_ids[test_pred != y]
    print(f"  判错的 ids: {wrong.tolist()}")

    # 与 summary.json 的 skipped_ids 对照
    print("=" * 70)
    print("4) 与交接口径对照")
    print(f"  bundle N=301  ==  {len(ids) == 301}")
    print(f"  test_acc 0.9805 ==  {abs(acc - 0.9805) < 1e-4}")
    print(f"  狗图 dodging 151 == {int(dog_mask.sum()) == 151}")
    print("DONE")


if __name__ == "__main__":
    main()
