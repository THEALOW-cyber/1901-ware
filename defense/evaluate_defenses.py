"""C 的防御评估主脚本。

对同一 ResNet-18 基线，评估输入变换类防御（JPEG / 中值滤波 / TTA）在
干净样本与对抗样本上的表现。对抗训练（改变权重）不在此脚本内运行，
其实现见 defense/adversarial_training.py（只做了冒烟自检）。

口径（与 docs/HANDOFF_to_C.md §3/§5 一致）：
  * 干净准确率 clean_acc：防御后仍判成真实标签 y_true 的比例。
  * 绕过率 bypass_rate：对抗样本防御后仍被判成攻击目标类 y_target 的比例
    （越低越有效）。主结果看 dodging（狗图）子集。
  * 二分类下 bypass + 恢复率(recovered=判回y_true) 之和为 1。

结果保存到 defense/results/defense_results.json 与 .csv。

用法（repo 根目录）：
  # 小样本自检（前 20 张）
  py -3.13 defense/evaluate_defenses.py --limit 20
  # 全量 301 张对抗样本 + 307 张干净测试集
  py -3.13 defense/evaluate_defenses.py
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from scripts.load_adversarial_bundle import load_adversarial_bundle  # noqa: E402
from model.model_wrapper import predict_fn  # noqa: E402
from defense.preprocess import jpeg_compress, median_filter  # noqa: E402
from defense.tta import tta_predict  # noqa: E402

OUT_DIR = REPO_ROOT / "defense" / "results"


def load_test_set(root: Path):
    images, labels, ids = [], [], []
    with (root / "manifest.csv").open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            p = root / row["path"]
            with Image.open(p) as im:
                arr = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
            images.append(arr)
            labels.append(int(row["label"]))
            ids.append(Path(row["path"]).stem)
    return np.stack(images), np.array(labels), np.array(ids)


# 每项防御：name -> (transform_fn, 是否在干净测试集上同样适用)
DEFENSES = [
    ("baseline", None),
    ("jpeg_q90", lambda x: jpeg_compress(x, 90)),
    ("jpeg_q75", lambda x: jpeg_compress(x, 75)),
    ("jpeg_q50", lambda x: jpeg_compress(x, 50)),
    ("jpeg_q30", lambda x: jpeg_compress(x, 30)),
    ("median_k3", lambda x: median_filter(x, 3)),
    ("median_k5", lambda x: median_filter(x, 5)),
    ("tta", tta_predict),
]


def evaluate(name, transform, clean, adv, y_true, y_target, dog_mask):
    t0 = time.time()
    if transform is None:
        clean_pred = predict_fn(clean)
        adv_pred = predict_fn(adv)
    elif name == "tta":
        clean_pred = tta_predict(clean)
        adv_pred = tta_predict(adv)
    else:
        clean_pred = predict_fn(transform(clean))
        adv_pred = predict_fn(transform(adv))

    clean_acc = float((clean_pred == y_true).mean())
    bypass = float((adv_pred == y_target).mean())
    recovered = float((adv_pred == y_true).mean())
    bypass_dog = float((adv_pred[dog_mask] == y_target[dog_mask]).mean())
    recovered_dog = float((adv_pred[dog_mask] == y_true[dog_mask]).mean())
    el = time.time() - t0
    return {
        "defense": name,
        "clean_acc": round(clean_acc, 4),
        "bypass_rate": round(bypass, 4),
        "recovered_rate": round(recovered, 4),
        "bypass_rate_dodging": round(bypass_dog, 4),
        "recovered_rate_dodging": round(recovered_dog, 4),
        "elapsed_sec": round(el, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=None, help="对抗样本前 N 张（小样本自检）")
    args = ap.parse_args()

    ids, clean, adv, y_true, y_target = load_adversarial_bundle()
    if args.limit is not None:
        n = args.limit
        clean, adv = clean[:n], adv[:n]
        y_true, y_target = y_true[:n], y_target[:n]
        print(f"[INFO] 小样本自检：仅用前 {n} 张对抗样本")
    dog_mask = y_true == 1
    print(f"[INFO] 对抗样本 N={len(y_true)}，狗图(dodging)={int(dog_mask.sum())}")

    # 干净测试集（307 张）用于干净准确率口径
    X_test, y_test, _ = load_test_set(REPO_ROOT / "data" / "test")
    print(f"[INFO] 干净测试集 N={len(y_test)}")

    rows = []
    print("\n" + "=" * 90)
    print(f"{'defense':<12} {'clean_acc':>10} {'bypass(301)':>12} "
          f"{'recover':>9} {'bypass_dog(151)':>16} {'recover_dog':>11} {'sec':>7}")
    print("-" * 90)
    for name, transform in DEFENSES:
        row = evaluate(name, transform, clean, adv, y_true, y_target, dog_mask)
        # 干净测试集上的干净准确率（307 张）
        if transform is None:
            ct = predict_fn(X_test)
        elif name == "tta":
            ct = tta_predict(X_test)
        else:
            ct = predict_fn(transform(X_test))
        row["clean_acc_307"] = round(float((ct == y_test).mean()), 4)
        rows.append(row)
        print(f"{row['defense']:<12} {row['clean_acc_307']:>10.4f} "
              f"{row['bypass_rate']:>12.4f} {row['recovered_rate']:>9.4f} "
              f"{row['bypass_rate_dodging']:>16.4f} {row['recovered_rate_dodging']:>11.4f} "
              f"{row['elapsed_sec']:>7.1f}")

    print("-" * 90)
    print("clean_acc        = 干净测试集(307)上的准确率（baseline 应为 0.9805）")
    print("bypass(301)      = 对抗样本仍被判成 y_target 的比例（越低越好）")
    print("bypass_dog(151)  = dodging 子集(狗图)绕过率（主结果）")

    # 保存
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    json_path = OUT_DIR / "defense_results.json"
    json_path.write_text(json.dumps({
        "note": "C 防御评估结果；对抗训练仅冒烟自检未运行，见 defense/adversarial_training.py",
        "baseline_test_acc": 0.9805,
        "num_adv": len(y_true),
        "num_dodging": int(dog_mask.sum()),
        "results": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")

    csv_path = OUT_DIR / "defense_results.csv"
    cols = ["defense", "clean_acc_307", "clean_acc", "bypass_rate",
            "recovered_rate", "bypass_rate_dodging", "recovered_rate_dodging",
            "elapsed_sec"]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"\n[SAVED] {json_path}")
    print(f"[SAVED] {csv_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
