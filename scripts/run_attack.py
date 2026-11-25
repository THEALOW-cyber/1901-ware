#!/usr/bin/env python3
"""End-to-end runner for the label-only boundary attack (B part).

Usage
-----
    python scripts/run_attack.py --config configs/attack_config.json

With the default config this uses the DEMO model and DEMO dataset, so the whole
pipeline is runnable today.  To run against A's real model:
    1. put A's fixed test split in data/test/ (see docs/interface_contract.md)
    2. write A's hard-label wrapper and point `model.predict_fn` at it
    3. set `dataset.mode` to "real" and `model.is_demo` to false in the config
    4. re-run this script

Outputs (all paths relative to the repository root):
    results/per_image_results.csv   one row per test image
    results/summary.json            aggregate metrics
    report/figures/*.svg            charts for the report
    results/success_cases/*.png     original / adversarial / diff grids
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.boundary_attack import BoundaryAttack  # noqa: E402
from src.data_utils import (
    load_test_set,
    make_demo_dataset,
    save_image,
)  # noqa: E402
from src.interface import load_predict_fn, validate_predict_fn  # noqa: E402
from src.visualize import distortion_scatter, queries_bar_chart, success_case_grid  # noqa: E402


def resolve(path: str | Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def summarize(results: list[dict], is_demo: bool) -> dict:
    n = len(results)
    succeeded = [r for r in results if r["success"]]
    queries = [int(r["queries"]) for r in results]
    l2s = [float(r["l2_normalized"]) for r in succeeded]
    linfs = [float(r["linf"]) for r in succeeded]

    def stats(values: list[float]) -> dict:
        if not values:
            return {"count": 0, "mean": None, "median": None, "min": None, "max": None}
        arr = np.asarray(values, dtype=np.float64)
        return {
            "count": int(arr.size),
            "mean": round(float(arr.mean()), 6),
            "median": round(float(np.median(arr)), 6),
            "min": round(float(arr.min()), 6),
            "max": round(float(arr.max()), 6),
        }

    return {
        "data_source": "DEMO_SYNTHETIC" if is_demo else "REAL_TEST_SET",
        "warning": (
            "Demo numbers only - do NOT report as experimental results."
            if is_demo
            else None
        ),
        "num_images": n,
        "num_success": len(succeeded),
        "success_rate": round(len(succeeded) / n, 4) if n else None,
        "queries": stats([float(q) for q in queries]),
        "successful_queries": stats([float(r["queries"]) for r in succeeded]),
        "l2_normalized": stats(l2s),
        "linf": stats(linfs),
        "per_image": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config", default="configs/attack_config.json", help="path to JSON config"
    )
    args = parser.parse_args()

    cfg = json.loads(resolve(args.config).read_text(encoding="utf-8"))
    ds_cfg, model_cfg = cfg["dataset"], cfg["model"]
    out_cfg = cfg["output"]
    is_demo = ds_cfg["mode"] == "demo" or bool(model_cfg.get("is_demo", False))
    image_size = tuple(int(v) for v in ds_cfg["image_size"])

    if ds_cfg["mode"] == "demo":
        images, labels, ids = make_demo_dataset(
            n_per_class=int(ds_cfg["n_demo_per_class"]),
            seed=int(ds_cfg["seed"]),
            image_size=(image_size[0], image_size[1]),
        )
    else:
        images, labels, ids = load_test_set(
            resolve(ds_cfg["test_root"]), image_size, ds_cfg.get("limit")
        )

    predict_fn = load_predict_fn(model_cfg["predict_fn"])
    validate_predict_fn(predict_fn, images[0])

    attack = BoundaryAttack(predict_fn=predict_fn, **cfg["attack"])
    results: list[dict] = []
    pairs: list[tuple[str, np.ndarray, np.ndarray]] = []

    print(f"mode={'DEMO' if is_demo else 'REAL'} | images={len(images)}")
    for idx, (image, label, image_id) in enumerate(zip(images, labels, ids)):
        result = attack.attack(image, int(label), image_id, seed_offset=idx)
        row = result.as_row()
        results.append(row)
        print(
            f"[{idx+1:02d}/{len(images)}] {image_id}: success={result.success} "
            f"queries={result.queries} l2_norm={result.l2_normalized:.4f}"
        )
        if result.success and result.best_adversarial is not None:
            if len(pairs) < int(out_cfg["max_success_cases"]):
                pairs.append((image_id, image, result.best_adversarial))

    csv_path = resolve(out_cfg["results_csv"])
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        writer.writeheader()
        writer.writerows(results)

    summary = summarize(results, is_demo)
    json_path = resolve(out_cfg["summary_json"])
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    figures_dir = resolve(out_cfg["figures_dir"])
    queries_bar_chart(results, figures_dir / "queries_per_image.svg")
    distortion_scatter(results, figures_dir / "distortion_vs_queries.svg")

    success_dir = resolve(out_cfg["success_dir"])
    if pairs:
        success_case_grid(pairs, success_dir / "success_cases.png")
        for name, original, adversarial in pairs:
            save_image(original, success_dir / f"{name}_original.png")
            save_image(adversarial, success_dir / f"{name}_adversarial.png")

    print(f"\nsummary: {json_path}")
    print(f"results: {csv_path}")
    print(f"figures: {figures_dir}")
    if is_demo:
        print("WARNING: DEMO numbers only. Replace the model with A's checkpoint "
              "before writing experimental results.")


if __name__ == "__main__":
    main()
