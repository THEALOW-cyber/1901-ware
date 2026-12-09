# -*- coding: utf-8 -*-
"""
猫狗数据集清洗脚本（单文件整合版）

流程：
  1. 扫描原始数据，生成快照清单 raw_manifest.csv
  2. 完整性校验（解码失败 / 损坏文件剔除）
  3. 去重（md5 完全重复 + pHash 近似重复，含跨类别冲突检测）
  4. 抽样生成人工复核清单 spotcheck_list.csv
  5. 读取人工复核结果，应用标签修正（可单独调用 review 子命令）
  6. 输出最终 clean_index.csv + clean_report.txt

用法：
  # 步骤1：清洗 + 生成待复核清单
  python clean.py run --raw-root raw --out-dir output

  # 步骤2：人工复核（逐张看图，回车确认 / 0=cat / 1=dog / s=跳过 / q=退出）
  python clean.py review --csv output/spotcheck_list.csv

  # 步骤3：应用复核结果，重新生成最终清单
  python clean.py run --raw-root raw --out-dir output

  # 只裁剪一部分数据快速测试（可选）
  python clean.py run --raw-root raw --out-dir output --limit 100
"""

import os
import sys
import json
import hashlib
import random
import argparse
from collections import Counter, defaultdict

import pandas as pd
from PIL import Image
import imagehash
from tqdm import tqdm


# --------------------------------------------------------------------------- #
# 配置与工具函数
# --------------------------------------------------------------------------- #
DEFAULT_LABEL_MAP = {"cat": 0, "dog": 1}
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def iter_images(root):
    """递归遍历目录下的图片文件"""
    for dirpath, _, files in os.walk(root):
        for fn in files:
            if os.path.splitext(fn)[1].lower() in IMG_EXTS:
                yield os.path.join(dirpath, fn)


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def infer_label(path, label_map):
    """按文件名前缀或父目录名推断标签"""
    name = os.path.basename(path).lower()
    for k, v in label_map.items():
        if name.startswith(k.lower()):
            return v
    parent = os.path.basename(os.path.dirname(path)).lower()
    return label_map.get(parent, -1)


# --------------------------------------------------------------------------- #
# 步骤1：完整性校验
# --------------------------------------------------------------------------- #
def step_integrity(records, out_dir):
    good, bad = [], []
    for r in tqdm(records, desc="[1/4] 完整性校验"):
        try:
            with Image.open(r["path"]) as im:
                im.verify()                      # 检测截断/损坏
            with Image.open(r["path"]) as im:
                mode = im.mode
                im = im.convert("RGB")            # 统一通道
                w, h = im.size
        except Exception as e:
            bad.append({**r, "reason": f"decode_error:{repr(e)}"})
            continue
        r.update({"width": w, "height": h, "orig_mode": mode})
        good.append(r)

    pd.DataFrame(bad).to_csv(os.path.join(out_dir, "removed_corrupt.csv"), index=False)
    print(f"[INFO] 损坏/无法解码: {len(bad)} 张")
    return good


# --------------------------------------------------------------------------- #
# 步骤2：去重（md5 + pHash）
# --------------------------------------------------------------------------- #
def step_dedup(good, phash_threshold, out_dir):
    removed = []

    # 2a. md5 完全重复
    by_md5 = defaultdict(list)
    for r in tqdm(good, desc="[2/4] md5 完全重复"):
        try:
            r["md5"] = file_md5(r["path"])
        except Exception as e:
            removed.append({**r, "reason": f"md5_error:{repr(e)}"})
            continue
        by_md5[r["md5"]].append(r)

    uniq = []
    for md5, group in by_md5.items():
        group.sort(key=lambda x: x["path"])       # 稳定保留第一张
        uniq.append(group[0])
        for dup in group[1:]:
            removed.append({**dup, "dup_of": group[0]["path"], "reason": "md5_exact"})

    print(f"[INFO] md5 去重后剩余: {len(uniq)} 张")

    # 2b. pHash 近似重复 + 跨类冲突
    seen = []          # list[(hash, record)]
    kept = []
    for r in tqdm(uniq, desc="[2/4] pHash 近似重复"):
        try:
            with Image.open(r["path"]) as im:
                h = imagehash.phash(im.convert("RGB"))
        except Exception as e:
            removed.append({**r, "reason": f"hash_error:{repr(e)}"})
            continue
        r["phash"] = str(h)

        hit = None
        for h2, r2 in seen:
            dist = h - h2
            if dist <= phash_threshold:
                hit = (r2, dist)
                break

        if hit is None:
            seen.append((h, r))
            kept.append(r)
        else:
            r2, dist = hit
            reason = "phash_near_dup"
            if r2["label"] != r["label"]:
                reason = "CROSS_LABEL_DUP"          # 同图不同标签，需人工确认
            removed.append({**r, "dup_of": r2["path"], "dist": dist, "reason": reason})

    pd.DataFrame(removed).to_csv(os.path.join(out_dir, "removed_duplicates.csv"), index=False)

    cross = [x for x in removed if x["reason"] == "CROSS_LABEL_DUP"]
    if cross:
        print(f"[WARN] 检测到 {len(cross)} 组跨类别重复，请人工确认标签！")
        print("       详见 removed_duplicates.csv 中 reason=CROSS_LABEL_DUP 的行")

    return kept


# --------------------------------------------------------------------------- #
# 步骤3：抽样
# --------------------------------------------------------------------------- #
def step_spotcheck_sample(kept, ratio, seed, out_dir):
    random.seed(seed)
    n = max(1, int(len(kept) * ratio))
    sample = random.sample(kept, min(n, len(kept)))

    cols = ["path", "label"]
    df = pd.DataFrame(sample)
    for c in ["width", "height", "md5", "phash"]:
        if c in df.columns:
            df[c] = df[c]
    df = df[[c for c in cols + ["width", "height", "md5", "phash"] if c in df.columns]]
    df = df.assign(verified="", correct_label="", note="")

    out = os.path.join(out_dir, "spotcheck_list.csv")
    df.to_csv(out, index=False)
    print(f"[INFO] 已抽样 {len(sample)} 张，请执行 review 子命令人工复核：")
    print(f"       python clean.py review --csv {out}")
    return df


# --------------------------------------------------------------------------- #
# 步骤4：应用人工复核结果
# --------------------------------------------------------------------------- #
def apply_label_fixes(kept, out_dir):
    p = os.path.join(out_dir, "spotcheck_list.csv")
    if not os.path.exists(p):
        return kept, []

    df = pd.read_csv(p, dtype={"correct_label": str, "verified": str}, keep_default_na=False)
    if "correct_label" not in df.columns:
        return kept, []

    mask = df["correct_label"].notna() & (df["correct_label"].str.strip() != "")
    fixes = df[mask]
    if len(fixes) == 0:
        print("[INFO] 未发现人工修正项")
        return kept, []

    mapping = {}
    for _, row in fixes.iterrows():
        try:
            new_label = int(float(row["correct_label"]))
        except (ValueError, TypeError):
            continue
        if new_label != row["label"]:
            mapping[row["path"]] = new_label

    log = []
    for r in kept:
        if r["path"] in mapping and mapping[r["path"]] != r["label"]:
            log.append({"path": r["path"], "old": r["label"], "new": mapping[r["path"]]})
            r["label"] = mapping[r["path"]]

    pd.DataFrame(log).to_csv(os.path.join(out_dir, "label_fixes.csv"), index=False)
    print(f"[INFO] 应用标签修正: {len(log)} 条")
    return kept, log


# --------------------------------------------------------------------------- #
# 报告
# --------------------------------------------------------------------------- #
def write_report(kept, out_dir):
    cnt = Counter(r["label"] for r in kept)
    lines = ["=== Clean Report ==="]

    def safe_len(name):
        p = os.path.join(out_dir, name)
        if os.path.exists(p):
            try:
                return len(pd.read_csv(p))
            except Exception:
                return "N/A"
        return 0

    lines.append(f"removed_corrupt   : {safe_len('removed_corrupt.csv')}")
    lines.append(f"removed_duplicate : {safe_len('removed_duplicates.csv')}")
    lines.append(f"label_fixed       : {safe_len('label_fixes.csv')}")
    lines.append(f"final_total       : {len(kept)}")
    lines.append(f"class_counts      : {dict(cnt)}")
    if cnt:
        lines.append(f"balance_ratio     : {min(cnt.values()) / max(cnt.values()):.4f}")

    text = "\n".join(lines)
    print("\n" + text)
    with open(os.path.join(out_dir, "clean_report.txt"), "w", encoding="utf-8") as f:
        f.write(text)


# --------------------------------------------------------------------------- #
# 子命令：人工复核
# --------------------------------------------------------------------------- #
def cmd_review(csv_path):
    df = pd.read_csv(
        csv_path,
        dtype={"correct_label": str, "verified": str},
        keep_default_na=False,
    )
    for i, row in df.iterrows():
        if str(row.get("verified", "")).strip().lower() in ("1", "y", "yes", "true"):
            continue
        path = row["path"]
        try:
            Image.open(path).show()
        except Exception as e:
            print(f"[skip] 无法打开 {path}: {e}")
            continue

        ans = input(
            f"[{i}] {os.path.basename(path)} (当前label={row['label']}) "
            f"回车=正确, 0=cat, 1=dog, s=跳过, q=退出: "
        ).strip().lower()

        if ans == "q":
            break
        if ans in ("0", "1"):
            df.at[i, "correct_label"] = ans
            df.at[i, "verified"] = "1"
        elif ans == "":
            df.at[i, "verified"] = "1"
        elif ans == "s":
            continue

    df.to_csv(csv_path, index=False)
    print(f"[INFO] 复核结果已保存: {csv_path}")


# --------------------------------------------------------------------------- #
# 主命令
# --------------------------------------------------------------------------- #
def cmd_run(args):
    os.makedirs(args.out_dir, exist_ok=True)

    # 标签映射
    label_map = {"cat": 0, "dog": 1}
    if args.label_map:
        label_map = json.loads(args.label_map)

    # 0. 扫描原始数据 + 快照
    print(f"[INFO] 扫描原始目录: {args.raw_root}")
    raw = []
    for p in iter_images(args.raw_root):
        raw.append({"path": p, "label": infer_label(p, label_map)})
    if args.limit:
        raw = raw[: args.limit]

    n_raw = len(raw)
    print(f"[INFO] 原始文件数: {n_raw}")
    if n_raw == 0:
        print("[ERROR] 未找到任何图片，请检查 --raw-root 路径")
        return

    pd.DataFrame(raw).to_csv(os.path.join(args.out_dir, "raw_manifest.csv"), index=False)

    # 1. 完整性
    good = step_integrity(raw, args.out_dir)

    # 2. 去重
    kept = step_dedup(good, args.phash_threshold, args.out_dir)

    # 3. 抽样
    step_spotcheck_sample(kept, args.spotcheck_ratio, args.spotcheck_seed, args.out_dir)

    # 4. 应用已有人工复核（第二次运行时生效）
    kept, fixes = apply_label_fixes(kept, args.out_dir)

    # 5. 输出最终清单
    final = pd.DataFrame(kept)
    cols = ["path", "label", "width", "height", "md5", "phash"]
    final = final[[c for c in cols if c in final.columns]]
    out_csv = os.path.join(args.out_dir, "clean_index.csv")
    final.to_csv(out_csv, index=False)

    # 6. 报告
    write_report(kept, args.out_dir)
    print(f"\n[DONE] 最终清单: {out_csv}，共 {len(final)} 条")


def build_parser():
    parser = argparse.ArgumentParser(description="猫狗数据集清洗脚本")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_run = sub.add_parser("run", help="执行清洗流程")
    p_run.add_argument("--raw-root", required=True, help="原始数据目录")
    p_run.add_argument("--out-dir", default="output", help="输出目录，默认 output")
    p_run.add_argument("--phash-threshold", type=int, default=5,
                       help="pHash 汉明距离阈值，<=该值判为近似重复，默认 5")
    p_run.add_argument("--spotcheck-ratio", type=float, default=0.03,
                       help="人工抽查比例，默认 0.03")
    p_run.add_argument("--spotcheck-seed", type=int, default=42, help="抽查抽样种子")
    p_run.add_argument("--label-map", default=None,
                       help='标签映射 JSON，如 \'{"cat":0,"dog":1}\'')
    p_run.add_argument("--limit", type=int, default=None,
                       help="仅处理前 N 张（调试用）")
    p_run.set_defaults(func=cmd_run)

    p_rev = sub.add_parser("review", help="人工复核")
    p_rev.add_argument("--csv", default="output/spotcheck_list.csv",
                       help="复核清单路径")
    p_rev.set_defaults(func=lambda a: cmd_review(a.csv))

    return parser


if __name__ == "__main__":
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)
