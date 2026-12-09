"""Load B's adversarial examples (sharded bundle) in one call — for part C.

Usage (from repo root):
    from scripts.load_adversarial_bundle import load_adversarial_bundle
    ids, clean, adv, y_true, y_target = load_adversarial_bundle()

The bundle is split into several part_*.npz files (~40 MB each) so no single
file exceeds GitHub's size limit.  This helper reads index.json and concatenates
them in order.  All arrays are float32 NHWC in [0,1]; row i of every array refers
to the same image ids[i].
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

DEFAULT_DIR = Path(__file__).resolve().parent.parent / "results" / "adversarial_bundle"


def load_adversarial_bundle(bundle_dir: str | Path = DEFAULT_DIR):
    """Return (ids, clean, adversarial, true_labels, target_labels).

    All arrays are aligned row-wise: clean[i] is the image, adversarial[i] is
    its adversarial version, ids[i] its name, y_target[i] the attack's goal
    class (0=normal/cat for a dog image = dodging).
    """
    bundle_dir = Path(bundle_dir)
    index = json.loads((bundle_dir / "index.json").read_text(encoding="utf-8"))

    ids_parts, clean_parts, adv_parts = [], [], []
    yt_parts, ytar_parts = [], []
    for shard in index["shards"]:
        d = np.load(bundle_dir / shard["file"], allow_pickle=True)
        ids_parts.append(d["ids"])
        clean_parts.append(d["clean"])
        adv_parts.append(d["adversarial"])
        yt_parts.append(d["true_labels"])
        ytar_parts.append(d["target_labels"])

    return (
        np.concatenate(ids_parts),
        np.concatenate(clean_parts).astype(np.float32),
        np.concatenate(adv_parts).astype(np.float32),
        np.concatenate(yt_parts),
        np.concatenate(ytar_parts),
    )


if __name__ == "__main__":
    import sys

    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIR
    ids, clean, adv, y_true, y_target = load_adversarial_bundle(target)
    print(f"loaded {len(ids)} adversarial examples from {target}")
    print(f"  clean     : {clean.shape} {clean.dtype} [{clean.min():.3f},{clean.max():.3f}]")
    print(f"  adversarial: {adv.shape} {adv.dtype} [{adv.min():.3f},{adv.max():.3f}]")
    print(f"  ids[0:5]  : {ids[:5].tolist()}")
    print(f"  y_true    : dog={(y_true == 1).sum()}, cat={(y_true == 0).sum()}")
