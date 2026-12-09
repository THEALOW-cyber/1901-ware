# clean.py
# 猫狗数据集清洗：完整性校验 -> md5 去重 -> pHash 近似去重 -> 抽样人工复核 -> 应用标签修正
# 子命令：
#   run     : 执行清洗流程
#   review  : 人工复核抽样清单
# 生产物（--out-dir 下）：
#   clean_index.csv              最终清单
#   duplicates_md5.csv           md5 去重被删明细（新增）
#   duplicates_phash.csv         pHash 近似去重被删明细（新增）
#   spotcheck_list.csv           抽样复核清单
#   label_fixes.csv              人工标签修正记录
#   clean_report.json / .txt     清洗统计报告
import os
import sys
import csv
import json
import argparse
import hashlib
from collections import defaultdict

import pandas as pd
from PIL import Image

try:
    import imagehash
    HAS_IMAGEHASH = True
except ImportError:
    HAS_IMAGEHASH = False

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# ---------------- 基础工具 ----------------

def is_image(path):
    return os.path.splitext(path)[1].lower() in IMG_EXTS


def scan_images(raw_root):
    """递归扫描图片，返回排序后的绝对/相对路径列表（排序保证可复现）"""
    paths = []
    for root, _, files in os.walk(raw_root):
        for fn in files:
            if is_image(fn):
                paths.append(os.path.join(root, fn))
    paths.sort()
    return paths


def infer_label(path):
    """从路径/文件名推断标签：cat=0, dog=1。推断不出返回 None"""
    low = path.lower()
    if "cat" in low:
        return 0
    if "dog" in low:
        return 1
    return None


def file_md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(chunk), b""):
            h.update(blk)
    return h.hexdigest()


def is_valid_image(path):
    """完整性校验：能打开、能 verify、能解码"""
    try:
        with Image.open(path) as im:
            im.verify()
        with Image.open(path) as im:
            im.convert("RGB").load()
        return True
    except Exception:
        return False


def progress(i, n, tag):
    """轻量进度输出，避免依赖 tqdm"""
    if n == 0:
        return
    if i == n or i % max(1, n // 20) == 0:
        sys.stdout.write(f"\r[{tag}] {i}/{n}")
        sys.stdout.flush()
        if i == n:
            sys.stdout.write("\n")


# ---------------- 去重（写明细日志） ----------------

def dedup_md5(records, out_dir):
    """md5 完全重复去重。被删明细写入 duplicates_md5.csv"""
    kept, seen = [], {}
    removed = []
    n = len(records)
    for i, r in enumerate(records, 1):
        h = file_md5(r["path"])
        if h in seen:
            removed.append({
                "removed_path": r["path"],
                "kept_path": seen[h],
                "reason": "md5",
                "md5": h,
            })
        else:
            seen[h] = r["path"]
            r["md5"] = h
            kept.append(r)
        progress(i, n, "md5 去重")

    if removed:
        pd.DataFrame(removed).to_csv(
            os.path.join(out_dir, "duplicates_md5.csv"), index=False, encoding="utf-8-sig")
    print(f"[INFO] md5 去重：删除 {len(removed)} 张，剩余 {len(kept)} 张"
          + (f"，明细 -> duplicates_md5.csv" if removed else ""))
    return kept, removed


def dedup_phash(records, out_dir, threshold=5):
    """pHash 近似重复去重。被删明细写入 duplicates_phash.csv"""
    if not HAS_IMAGEHASH:
        print("[WARN] 未安装 imagehash，跳过 pHash 近似去重（pip install imagehash）")
        return records, []

    kept, removed = [], []
    seen_hashes = []  # [(hash, path)]
    n = len(records)
    for i, r in enumerate(records, 1):
        try:
            with Image.open(r["path"]) as im:
                ph = imagehash.phash(im.convert("RGB"))
        except Exception as e:
            print(f"[WARN] pHash 读取失败，跳过 {r['path']}: {e}")
            r["phash"] = ""
            kept.append(r)
            progress(i, n, "pHash 去重")
            continue

        dup_of, best = None, None
        for h2, p2 in seen_hashes:
            d = ph - h2  # 海明距离
            if best is None or d < best:
                best, dup_of = d, p2
        if best is not None and best <= threshold:
            removed.append({
                "removed_path": r["path"],
                "kept_path": dup_of,
                "reason": "phash",
                "pHash": str(ph),
                "hamming_distance": int(best),
            })
        else:
            seen_hashes.append((ph, r["path"]))
            r["phash"] = str(ph)
            kept.append(r)
        progress(i, n, "pHash 去重")

    if removed:
        pd.DataFrame(removed).to_csv(
            os.path.join(out_dir, "duplicates_phash.csv"), index=False, encoding="utf-8-sig")
    print(f"[INFO] pHash 去重（阈值 {threshold}）：删除 {len(removed)} 张，剩余 {len(kept)} 张"
          + (f"，明细 -> duplicates_phash.csv" if removed else ""))
    return kept, removed


# ---------------- 抽样复核 ----------------

def make_spotcheck(records, out_dir, ratio, seed=42):
    """分层抽样生成复核清单，写入 spotcheck_list.csv"""
    if ratio <= 0 or not records:
        print("[INFO] 未生成复核清单（ratio=0 或记录为空）")
        return
    import random
    rng = random.Random(seed)
    by_label = defaultdict(list)
    for r in records:
        by_label[r["label"]].append(r)

    sampled = []
    for label, rows in by_label.items():
        k = max(1, int(round(len(rows) * ratio)))
        k = min(k, len(rows))
        sampled += rng.sample(rows, k)

    out = [{
        "path": r["path"],
        "label": r["label"],
        "correct_label": "",   # 留空，人工填
        "verified": "",        # 留空，review 标记
    } for r in sampled]

    pd.DataFrame(out).to_csv(
        os.path.join(out_dir, "spotcheck_list.csv"), index=False, encoding="utf-8-sig")
    print(f"[INFO] 已抽样 {len(out)} 张，请执行 review 子命令人工复核：\n"
          f"        python clean.py review --csv {os.path.join(out_dir, 'spotcheck_list.csv')}")


# ---------------- 应用人工修正 ----------------

def apply_label_fixes(kept, out_dir):
    p = os.path.join(out_dir, "spotcheck_list.csv")
    if not os.path.exists(p):
        return kept, []

    df = pd.read_csv(p, dtype={"correct_label": str, "verified": str},
                     keep_default_na=False)
    if "correct_label" not in df.columns:
        return kept, []

    mask = df["correct_label"].notna() & (df["correct_label"].astype(str).str.strip() != "")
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
        if new_label != int(row["label"]):
            mapping[row["path"]] = new_label

    log = []
    for r in kept:
        if r["path"] in mapping and mapping[r["path"]] != r["label"]:
            log.append({"path": r["path"], "old": r["label"], "new": mapping[r["path"]]})
            r["label"] = mapping[r["path"]]

    if log:
        pd.DataFrame(log).to_csv(
            os.path.join(out_dir, "label_fixes.csv"), index=False, encoding="utf-8-sig")
    print(f"[INFO] 应用标签修正: {len(log)} 条")
    return kept, log


# ---------------- 报告 ----------------

def write_report(records, n_raw, n_corrupt, n_dup_md5, n_dup_phash, n_fixed, out_dir):
    counts = defaultdict(int)
    for r in records:
        counts[int(r["label"])] += 1
    total = len(records)
    c0, c1 = counts.get(0, 0), counts.get(1, 0)
    balance = (min(c0, c1) / max(c0, c1)) if max(c0, c1) > 0 else 0.0

    report = {
        "raw_total": n_raw,
        "removed_corrupt": n_corrupt,
        "removed_duplicate_md5": n_dup_md5,
        "removed_duplicate_phash": n_dup_phash,
        "removed_duplicate_total": n_dup_md5 + n_dup_phash,
        "label_fixed": n_fixed,
        "final_total": total,
        "class_counts": {str(k): v for k, v in counts.items()},
        "balance_ratio": round(balance, 4),
    }

    with open(os.path.join(out_dir, "clean_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    lines = ["=== Clean Report ==="]
    lines.append(f"raw_total              : {n_raw}")
    lines.append(f"removed_corrupt        : {n_corrupt}")
    lines.append(f"removed_duplicate(md5) : {n_dup_md5}")
    lines.append(f"removed_duplicate(pHash): {n_dup_phash}")
    lines.append(f"label_fixed            : {n_fixed}")
    lines.append(f"final_total            : {total}")
    lines.append(f"class_counts           : {dict(counts)}")
    lines.append(f"balance_ratio          : {round(balance, 4)}")
    text = "\n".join(lines)
    with open(os.path.join(out_dir, "clean_report.txt"), "w", encoding="utf-8") as f:
        f.write(text + "\n")
    print("\n" + text)
    return report


# ---------------- 子命令实现 ----------------

def cmd_run(args):
    raw_root = args.raw_root
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"[INFO] 扫描原始目录: {raw_root}")
    paths = scan_images(raw_root)
    n_raw = len(paths)
    print(f"[INFO] 原始文件数: {n_raw}")

    # 1/4 完整性校验
    records, n_corrupt = [], 0
    for i, p in enumerate(paths, 1):
        if is_valid_image(p):
            label = infer_label(p)
            if label is None:
                print(f"[WARN] 无法推断标签，跳过: {p}")
                continue
            records.append({"path": p, "label": label})
        else:
            n_corrupt += 1
        progress(i, n_raw, "完整性校验")
        if i == n_raw:
            print(f"[INFO] 损坏/无法解码: {n_corrupt} 张")

    # 2/4 md5 完全重复
    records, rm_md5 = dedup_md5(records, out_dir)

    # 2/4 pHash 近似重复
    records, rm_phash = dedup_phash(records, out_dir, threshold=args.phash_threshold)

    # 抽样复核清单
    make_spotcheck(records, out_dir, args.spotcheck_ratio, seed=args.seed)

    # 应用人工修正
    records, fixes = apply_label_fixes(records, out_dir)

    # 报告
    write_report(records, n_raw, n_corrupt, len(rm_md5), len(rm_phash), len(fixes), out_dir)

    # 最终清单
    df = pd.DataFrame(records)
    cols = [c for c in ["path", "label", "md5", "phash"] if c in df.columns]
    df[cols].to_csv(os.path.join(out_dir, "clean_index.csv"), index=False, encoding="utf-8-sig")
    print(f"\n[DONE] 最终清单: {os.path.join(out_dir, 'clean_index.csv')}，共 {len(records)} 条")
    return 0


def cmd_review(args):
    csv_path = args.csv
    if not os.path.exists(csv_path):
        print(f"[ERROR] 文件不存在: {csv_path}")
        return 1

    df = pd.read_csv(csv_path, dtype={"correct_label": str, "verified": str},
                     keep_default_na=False)
    for col in ["correct_label", "verified"]:
        if col not in df.columns or str(df[col].dtype) != "object":
            df[col] = ""

    from PIL import Image as _Image
    n = len(df)
    for i, row in df.iterrows():
        if str(row.get("verified", "")).strip() == "1":
            continue
        path = row["path"]
        cur = row["label"]
        try:
            _Image.open(path).show()
        except Exception as e:
            print(f"[WARN] 无法打开 {path}: {e}")
            continue
        prompt = (f"[{i}] {os.path.basename(path)} (当前label={cur}) "
                  f"回车=正确, 0=cat, 1=dog, s=跳过, q=退出：")
        ans = input(prompt).strip()
        if ans == "q":
            break
        elif ans == "s":
            continue
        elif ans == "":
            df.at[i, "verified"] = "1"
        elif ans in ("0", "1"):
            df.at[i, "correct_label"] = ans
            df.at[i, "verified"] = "1"
        else:
            print("  无效输入，已跳过")
        df.to_csv(csv_path, index=False, encoding="utf-8-sig")

    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    print(f"[INFO] 复核结果已保存: {csv_path}")
    return 0


# ---------------- CLI ----------------

def build_parser():
    ap = argparse.ArgumentParser(description="猫狗数据集清洗工具")
    sub = ap.add_subparsers(dest="cmd")

    p_run = sub.add_parser("run", help="执行清洗流程")
    p_run.add_argument("--raw-root", required=True, help="原始图片目录")
    p_run.add_argument("--out-dir", default="output", help="输出目录")
    p_run.add_argument("--spotcheck-ratio", type=float, default=0.0, help="抽样复核比例 0~1")
    p_run.add_argument("--phash-threshold", type=int, default=5, help="pHash 海明距离阈值")
    p_run.add_argument("--seed", type=int, default=42, help="抽样随机种子")
    p_run.set_defaults(func=cmd_run)

    p_rev = sub.add_parser("review", help="人工复核抽样清单")
    p_rev.add_argument("--csv", required=True, help="复核 csv 路径")
    p_rev.set_defaults(func=cmd_review)

    return ap


def main():
    ap = build_parser()
    args = ap.parse_args()
    if not getattr(args, "func", None):
        ap.print_help()
        return 1
    return args.func(args) or 0


if __name__ == "__main__":
    sys.exit(main())
