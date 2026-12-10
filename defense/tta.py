"""C 的输入变换集成（TTA）防御。

思路（与 PPT "3 模型投票" 降级方案一致，见 docs/PPT_alignment.md §3.1）：
不训练新模型，而是对同一张图生成多个变换视图（多尺度 / 多裁剪 / 水平翻转），
各自推理后对 softmax 概率求平均再取 argmax，用"视图多样性"替代"模型多样性"。

输入/输出与 predict_fn 契约一致：float32 NHWC [0,1]。

运行（在 repo 根目录，自检）：
    py -3.13 defense/tta.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from model.model_wrapper import (  # noqa: E402
    IMAGENET_MEAN,
    IMAGENET_STD,
    IMG_SIZE,
    _get_model,
)

_CROP = IMG_SIZE  # 224


def _to_uint8(img: np.ndarray) -> np.ndarray:
    return (np.clip(img, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def _resize_center_crop(img: np.ndarray, scale: float) -> np.ndarray:
    """把图缩放到 scale*224 的边长，再中心裁剪回 224。"""
    side = max(1, int(round(_CROP * scale)))
    pil = Image.fromarray(_to_uint8(img), mode="RGB").resize(
        (side, side), Image.Resampling.BILINEAR
    )
    if side >= _CROP:
        left = (side - _CROP) // 2
        top = (side - _CROP) // 2
        pil = pil.crop((left, top, left + _CROP, top + _CROP))
    else:
        # 缩小后 pad 回 224（reflect）
        pil = Image.fromarray(np.pad(np.asarray(pil),
                                     ((0, _CROP - side), (0, _CROP - side), (0, 0)),
                                     mode="reflect"), mode="RGB")
    return np.asarray(pil, dtype=np.float32) / 255.0


def _corner_crops(img: np.ndarray) -> list[np.ndarray]:
    """从 upscaled(256) 图上取 4 角 + 中心 5 个 224 裁剪。"""
    side = 256
    pil = Image.fromarray(_to_uint8(img), mode="RGB").resize(
        (side, side), Image.Resampling.BILINEAR
    )
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    crops = []
    for (r0, c0) in [(0, 0), (0, side - _CROP), (side - _CROP, 0),
                     (side - _CROP, side - _CROP),
                     ((side - _CROP) // 2, (side - _CROP) // 2)]:
        crops.append(arr[r0:r0 + _CROP, c0:c0 + _CROP])
    return crops


def make_views(img: np.ndarray) -> np.ndarray:
    """生成一张图的所有 TTA 视图，返回 (V, 224, 224, 3) float32。

    视图清单（共 16）：
      1. 原始
      2. 水平翻转
      3. 1.14× 放大 + 中心裁剪
      4. 1.14× 放大 + 中心裁剪 + 翻转
      5. 0.875× 缩小 + pad
      6. 0.875× 缩小 + pad + 翻转
      7-11. 放大到 256 的 5 裁剪（4 角 + 中心）
      12-16. 上述 5 裁剪的水平翻转
    """
    img = np.asarray(img, dtype=np.float32)
    views = [img, img[:, ::-1, :]]
    up = _resize_center_crop(img, 1.14)
    views += [up, up[:, ::-1, :]]
    down = _resize_center_crop(img, 0.875)
    views += [down, down[:, ::-1, :]]
    for c in _corner_crops(img):
        views += [c, c[:, ::-1, :]]
    return np.stack(views)


def predict_proba(images: np.ndarray) -> np.ndarray:
    """返回 softmax 概率 (N, 2)。与 predict_fn 相同的归一化，但不取 argmax。"""
    images = np.asarray(images, dtype=np.float32)
    if images.ndim == 3:
        images = images[None, ...]
    if images.shape[1:3] != (IMG_SIZE, IMG_SIZE):
        resized = []
        for im in images:
            pil = Image.fromarray(_to_uint8(im)).resize(
                (IMG_SIZE, IMG_SIZE), Image.Resampling.BILINEAR
            )
            resized.append(np.asarray(pil, dtype=np.float32) / 255.0)
        images = np.stack(resized)
    tensor = torch.from_numpy(images).permute(0, 3, 1, 2).contiguous()
    mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    tensor = (tensor - mean) / std
    with torch.no_grad():
        logits = _get_model()(tensor)
    return F.softmax(logits, dim=1).numpy()


def tta_predict(images: np.ndarray) -> np.ndarray:
    """TTA 预测：对每张图生成 16 个视图、softmax 平均、argmax。"""
    images = np.asarray(images, dtype=np.float32)
    single = images.ndim == 3
    if single:
        images = images[None, ...]
    labels = []
    for img in images:
        views = make_views(img)
        proba = predict_proba(views)  # (V, 2)
        labels.append(int(np.argmax(proba.mean(axis=0))))
    res = np.array(labels)
    return res[0] if single else res


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.random((2, 224, 224, 3)).astype(np.float32)
    v = make_views(x[0])
    print(f"views shape = {v.shape}")
    p = predict_proba(x)
    print(f"proba shape = {p.shape}, sum(axis1) = {p.sum(axis=1)}")
    t = tta_predict(x)
    print(f"tta_predict labels = {t}")
    print("tta self-test OK")
