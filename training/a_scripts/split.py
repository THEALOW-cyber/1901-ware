
import os, json, random, hashlib, argparse
import pandas as pd

def file_md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def stratified_split(df, ratios, seed):
    rng = random.Random(seed)
    splits = {k: [] for k in ratios}
    for label, grp in df.groupby("label"):
        # 用 md5 排序，保证与文件系统顺序无关
        rows = sorted(grp.to_dict("records"), key=lambda r: file_md5(r["path"]))
        rng.shuffle(rows)
        n = len(rows)
        n_train = int(round(n * ratios["train"]))
        n_val = int(round(n * ratios["val"]))
        splits["train"] += rows[:n_train]
        splits["val"] += rows[n_train:n_train + n_val]
        splits["test"] += rows[n_train + n_val:]
    for k in splits:
        splits[k] = sorted(splits[k], key=lambda r: r["path"])
    return splits

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default="output/clean_index.csv")
    ap.add_argument("--out", default="output/splits")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train", type=float, default=0.7)
    ap.add_argument("--val", type=float, default=0.15)
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    assert {"path", "label"} <= set(df.columns), "CSV 缺 path/label 列"
    df = df[df["label"].isin([0, 1])].reset_index(drop=True)

    ratios = {"train": args.train, "val": args.val,
              "test": round(1 - args.train - args.val, 6)}
    splits = stratified_split(df, ratios, args.seed)

    os.makedirs(args.out, exist_ok=True)
    manifest = {
        "seed": args.seed,
        "ratios": ratios,
        "source_csv": os.path.abspath(args.csv),
        "counts": {k: len(v) for k, v in splits.items()},
        "class_counts": {k: pd.Series([r["label"] for r in v]).value_counts().to_dict()
                         for k, v in splits.items()},
    }
    for name, rows in splits.items():
        pd.DataFrame(rows).to_csv(os.path.join(args.out, f"{name}.csv"), index=False)
    with open(os.path.join(args.out, "split_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(json.dumps(manifest["counts"], ensure_ascii=False))
    print(json.dumps(manifest["class_counts"], ensure_ascii=False))
    print(f"[DONE] 划分清单已写入 {args.out}/")

if __name__ == "__main__":
    main()
