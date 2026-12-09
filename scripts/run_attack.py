#!/usr/bin/env python3
"""End-to-end runner for the targeted label-only boundary attack (B part).

Usage
-----
    python scripts/run_attack.py --config configs/attack_config.json

The default config points at A's real model and fixed test split, so one command
reproduces the reported results.  The DEMO path (synthetic data + placeholder
model) is preserved only as a backup config, configs/attack_config_demo.json.

Each attack is TARGETED: the goal class is fixed before the run.  For a
violating (dog) image the target is normal (cat), i.e. dodging, which is the
GOAL defined in the project threat model.  Results are reported with the dog
subset as the primary dodging metric and the full set as a secondary view.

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
    evaluated = [r for r in results if r["evaluable"]]
    skipped = [r for r in results if not r["evaluable"]]
    n = len(evaluated)
    succeeded = [r for r in evaluated if r["success"]]
    queries = [int(r["queries"]) for r in evaluated]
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

    # Primary metric: dodging (violating -> normal), i.e. the dog subset whose
    # target class is 0 (normal/cat).  This matches the GOAL in the threat model.
    dodging = [
        r
        for r in evaluated
        if int(r["true_label"]) == 1 and int(r.get("target_label") or 0) == 0
    ]
    dodging_ok = [r for r in dodging if r["success"]]

    return {
        "data_source": "DEMO_SYNTHETIC" if is_demo else "REAL_TEST_SET",
        "warning": (
            "Demo numbers only - do NOT report as experimental results."
            if is_demo
            else None
        ),
        "goal": "targeted evasion / dodging (violating->normal)",
        "num_images_total": len(results),
        "num_images_evaluated": n,
        "num_images_skipped": len(skipped),
        "skipped_ids": [r["image_id"] for r in skipped],
        "clean_accuracy_on_this_split": (
            round(n / len(results), 4) if results else None
        ),
        "num_success": len(succeeded),
        "attack_success_rate": round(len(succeeded) / n, 4) if n else None,
        "queries": stats([float(q) for q in queries]),
        "successful_queries": stats([float(r["queries"]) for r in succeeded]),
        "l2_normalized": stats(l2s),
        "linf": stats(linfs),
        "dodging": {
            "num_images": len(dodging),
            "num_success": len(dodging_ok),
            "attack_success_rate": (
                round(len(dodging_ok) / len(dodging), 4) if dodging else None
            ),
            "queries": stats([float(r["queries"]) for r in dodging]),
            "successful_queries": stats([float(r["queries"]) for r in dodging_ok]),
            "l2_normalized": stats([float(r["l2_normalized"]) for r in dodging_ok]),
            "linf": stats([float(r["linf"]) for r in dodging_ok]),
        },
        "per_image": results,
    }


def export_adversarial_bundle(
    bundle: list[tuple[str, np.ndarray, np.ndarray, int, int]],
    out_dir: Path,
    chunk_size: int = 60,
) -> None:
    """Save ALL successful attacks as raw float32 arrays for part C.

    PNGs are uint8-quantised and only a few are kept for display; this bundle
    preserves the exact adversarial images the attack produced, with their
    clean counterparts and labels, so defence evaluation needs no re-run.

    Written as several shards of at most ``chunk_size`` images each so no single
    file exceeds GitHub's 100 MB limit (60 x 224x224x3 float32 x2 ~= 40 MB).
    An ``index.json`` lists the shards; scripts/load_adversarial_bundle.py
    loads them all into memory in one call.
    """
    if not bundle:
        return
    ids = [b[0] for b in bundle]
    clean = np.stack([b[1] for b in bundle]).astype(np.float32)       # (N,H,W,3)
    adv = np.stack([b[2] for b in bundle]).astype(np.float32)         # (N,H,W,3)
    y_true = np.asarray([b[3] for b in bundle], dtype=np.int64)
    y_target = np.asarray([b[4] for b in bundle], dtype=np.int64)

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    # Remove stale shards from a previous (possibly larger) run.
    for old in out_dir.glob("part_*.npz"):
        old.unlink()

    shards: list[dict] = []
    for i, start in enumerate(range(0, len(ids), chunk_size)):
        end = min(start + chunk_size, len(ids))
        name = f"part_{i:03d}.npz"
        np.savez_compressed(
            out_dir / name,
            ids=np.asarray(ids[start:end]),
            clean=clean[start:end],
            adversarial=adv[start:end],
            true_labels=y_true[start:end],
            target_labels=y_target[start:end],
        )
        shards.append({"file": name, "start": start, "end": end, "count": end - start})
    (out_dir / "index.json").write_text(
        json.dumps({"total": len(ids), "shards": shards}, indent=2), encoding="utf-8"
    )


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
    # Every successful attack (not just the first few shown in the figure) is
    # exported as float32 arrays so part C can run defence evaluation without
    # relying on quantised PNGs or re-running the attack.
    adv_bundle: list[tuple[str, np.ndarray, np.ndarray, int, int]] = []

    print(f"mode={'DEMO' if is_demo else 'REAL'} | images={len(images)}")
    # Standard adversarial-attack protocol: only attack samples the model
    # classifies CORRECTLY when clean.  A sample the model already gets wrong
    # has no clean decision to flip, so counting it would inflate/deflate the
    # success rate.  We still record it (evaluable=0) for transparency.
    all_batch = np.stack(images)
    orig_preds = np.asarray(predict_fn(all_batch))

    # Init references: one real image per predicted class, used as the starting
    # point when pure-noise initialisation fails (strong/biased models can
    # classify every OOD image as a single class).  Index by predicted label.
    ref_by_class: dict[int, np.ndarray] = {}
    for img, pr in zip(images, orig_preds):
        ref_by_class.setdefault(int(pr), img)

    for idx, (image, label, image_id) in enumerate(zip(images, labels, ids)):
        orig_pred = int(orig_preds[idx])
        evaluable = orig_pred == int(label)
        if not evaluable:
            # Model already misclassifies this clean image; skip attack.
            from src.boundary_attack import AttackResult

            result = AttackResult(
                image_id=image_id,
                true_label=int(label),
                orig_pred=orig_pred,
                evaluable=False,
                adversarial_label=orig_pred,
                success=False,
                queries=0,
                init_queries=0,
                iterations=0,
                elapsed_seconds=0.0,
            )
        else:
            # TARGETED: fix the goal class before the run.  For a violating
            # (dog, label=1) image the target is normal (cat, label=0), i.e.
            # dodging.  Reference = a real image of the target class, for
            # robust init when pure noise lands in the wrong class.
            target = 1 - orig_pred
            ref = ref_by_class.get(target)
            result = attack.attack(
                image,
                orig_pred,
                image_id,
                seed_offset=idx,
                init_reference=ref,
                target_label=target,
            )
            result.orig_pred = orig_pred
            result.evaluable = True
        row = result.as_row()
        results.append(row)
        tag = "攻击" if evaluable else "跳过(模型本来就错)"
        print(
            f"[{idx+1:02d}/{len(images)}] {image_id}: {tag} "
            f"orig_pred={orig_pred} true={label} "
            f"{('success=' + str(result.success) + ' queries=' + str(result.queries) + ' l2_norm=' + format(result.l2_normalized, '.4f')) if evaluable else ''}"
        )
        if evaluable and result.success and result.best_adversarial is not None:
            adv_bundle.append(
                (
                    image_id,
                    np.asarray(image, dtype=np.float32),
                    np.asarray(result.best_adversarial, dtype=np.float32),
                    int(label),
                    int(result.target_label),
                )
            )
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
    evaluated_rows = [r for r in results if r["evaluable"]]
    queries_bar_chart(evaluated_rows, figures_dir / "queries_per_image.svg")
    distortion_scatter(evaluated_rows, figures_dir / "distortion_vs_queries.svg")

    success_dir = resolve(out_cfg["success_dir"])
    if pairs:
        # Drop display images left over from a previous (possibly different)
        # run, so the directory always matches the current results table.
        for pattern in ("*_original.png", "*_adversarial.png", "success_cases.png"):
            for old in success_dir.glob(pattern):
                old.unlink()
        success_case_grid(pairs, success_dir / "success_cases.png")
        for name, original, adversarial in pairs:
            save_image(original, success_dir / f"{name}_original.png")
            save_image(adversarial, success_dir / f"{name}_adversarial.png")

    bundle_path = resolve(out_cfg["adversarial_bundle"])
    export_adversarial_bundle(
        adv_bundle, bundle_path, chunk_size=int(out_cfg.get("bundle_chunk_size", 60))
    )

    print(f"\nsummary: {json_path}")
    print(f"results: {csv_path}")
    print(f"figures: {figures_dir}")
    print(f"adversarial bundle (for C): {bundle_path}")
    if is_demo:
        print("WARNING: DEMO numbers only. Replace the model with A's checkpoint "
              "before writing experimental results.")


if __name__ == "__main__":
    main()
