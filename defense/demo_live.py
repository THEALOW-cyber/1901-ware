"""C 部分 live demo：单张图「攻击得逞 → 防御救回」现场演示。

在任意目录下均可运行（自动定位 repo 根，兼容 clone 目录名 1901-ware / 1901-ware-team）：
    python defense/demo_live.py                      # 默认 dog.287（三段对照最干净）
    python defense/demo_live.py --image dog.1        # 换一个 dog 样本
    python defense/demo_live.py --no-tta             # 跳过 TTA（更快）
    python defense/demo_live.py --list               # 列出前 20 个 dog 样本 id
    python defense/demo_live.py --slow 2.5 --show    # 录屏模式：逐行慢放 + 跑完弹三连图

现场 30 秒讲法（对着终端输出念）：
    1) clean original          -> dog   （模型正常分类）
    2) adversarial (attacked)  -> cat   （B 的 Boundary Attack 扰动骗过模型 = 攻击得逞）
    3) + JPEG q90              -> dog   （输入变换防御救回）
    4) + median k3             -> cat   （对照：不是所有防御都有效）
    5) + TTA (16 views)        -> dog   （集成视图防御救回）

每行的 "<-- ..." 注释是**根据真实预测动态生成**的，不会预设结果。

依赖：torch / numpy / Pillow，纯 CPU，约 5~15 秒。
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

# ---- 自适应定位 repo 根 ----
_HERE = Path(__file__).resolve().parent
if _HERE.name == "defense":
    REPO = _HERE.parent
else:
    REPO = _HERE
    for _name in ("1901-ware-team", "1901-ware"):
        if (REPO / _name).is_dir():
            REPO = REPO / _name
            break
sys.path.insert(0, str(REPO))

from model.model_wrapper import _get_model  # noqa: E402
from defense.preprocess import jpeg_compress, median_filter  # noqa: E402
from defense.tta import predict_proba, make_views  # noqa: E402
from scripts.load_adversarial_bundle import load_adversarial_bundle  # noqa: E402

LABELS = {0: "cat", 1: "dog"}


def show(name: str, proba: np.ndarray, note: str = "") -> str:
    """proba: shape (2,) softmax = [P(cat), P(dog)]."""
    label = int(np.argmax(proba))
    conf = float(proba[label]) * 100.0
    line = f"{name:<24} -> {LABELS[label]:>3}  (conf {conf:5.1f}%)"
    return line + note if note else line


def _out(line: str, slow: float):
    print(line)
    if slow > 0:
        time.sleep(slow)


def demo_one(clean, adv, y_true: int, y_target: int,
             use_tta: bool, save_path: str | None, slow: float = 0.0):
    _out("=" * 70, slow)
    _out(show("1) clean original", predict_proba(clean[None])[0]), slow)

    p_adv = predict_proba(adv[None])[0]
    adv_label = int(np.argmax(p_adv))
    adv_note = ("   <-- attack succeeds" if adv_label == y_target
                else "   <-- attack failed to fool")
    _out(show("2) adversarial (attacked)", p_adv, adv_note), slow)

    jpeg = jpeg_compress(adv, 90)
    p_jpeg = predict_proba(jpeg[None])[0]
    jpeg_note = ("   <-- defense recovers" if int(np.argmax(p_jpeg)) == y_true
                 else "   <-- still fooled")
    _out(show("3) + JPEG q90", p_jpeg, jpeg_note), slow)

    med = median_filter(adv, 3)
    p_med = predict_proba(med[None])[0]
    med_note = ("   <-- weaker defense, still fooled"
                if int(np.argmax(p_med)) != y_true else "   <-- also recovers")
    _out(show("4) + median k3", p_med, med_note), slow)

    if use_tta:
        views = make_views(adv)
        p_tta = predict_proba(views).mean(axis=0)
        tta_note = ("   <-- ensemble recovers" if int(np.argmax(p_tta)) == y_true
                    else "   <-- still fooled")
        _out(show(f"5) + TTA ({len(views)} views)", p_tta, tta_note), slow)
    _out("=" * 70, slow)

    if save_path:
        from PIL import Image
        panels = []
        for im in (clean, adv, jpeg):
            u8 = (np.clip(im, 0, 1) * 255).round().astype(np.uint8)
            panels.append(Image.fromarray(u8, "RGB"))
        w = sum(p.width for p in panels) + 8 * (len(panels) - 1)
        canvas = Image.new("RGB", (w, max(p.height for p in panels)), (255, 255, 255))
        x = 0
        for p in panels:
            canvas.paste(p, (x, 0))
            x += p.width + 8
        canvas.save(save_path)
        print(f"[saved] {save_path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default="dog.287")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--save", default=None)
    ap.add_argument("--slow", type=float, default=0.0,
                    help="每行输出后暂停 N 秒（录屏时用，如 --slow 2.5）")
    ap.add_argument("--show", action="store_true",
                    help="跑完自动用系统看图器打开三连图")
    args = ap.parse_args()

    if not (REPO / "weights" / "best.pt").exists():
        print(f"[error] weights/best.pt not found under {REPO}", file=sys.stderr)
        sys.exit(1)

    ids, clean, adv, y_true, y_target = load_adversarial_bundle()

    if args.list:
        dog_ids = [str(i) for i in ids[y_true == 1]]
        print(f"{len(dog_ids)} dog images; first 20:")
        for d in dog_ids[:20]:
            print("  ", d)
        return

    target = args.image
    idx = None
    for k, i in enumerate(ids):
        if str(i) == target:
            idx = k
            break
    if idx is None:
        for k, i in enumerate(ids):
            if target in str(i):
                idx = k
                break
    if idx is None:
        idx = int(np.where(y_true == 1)[0][0])
        print(f"[warn] '{target}' not found, using '{ids[idx]}'")

    print(f"# image: {ids[idx]}   (true label: {LABELS[int(y_true[idx])]})")
    _get_model()  # 预热加载 best.pt（约几秒）
    save = args.save if args.save else str(
        REPO / "defense" / "results" / f"demo_live_{ids[idx]}.png")
    demo_one(clean[idx], adv[idx], int(y_true[idx]), int(y_target[idx]),
             use_tta=not args.no_tta, save_path=save, slow=args.slow)
    if args.show and os.path.exists(save):
        os.startfile(save)


if __name__ == "__main__":
    main()
