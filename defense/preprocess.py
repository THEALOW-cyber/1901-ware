"""C 的输入变换防御：JPEG 压缩 与 中值滤波。

两者都是"先变换图像、再喂给原 ResNet-18 推理"的轻量防御，不改变模型权重。
输入/输出均为 float32 NHWC [0,1]，与 predict_fn 的输入契约一致。

运行（在 repo 根目录，自检）：
    py -3.13 defense/preprocess.py
"""
from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageFilter


def _to_uint8(images: np.ndarray) -> np.ndarray:
    return (np.clip(images, 0.0, 1.0) * 255.0).round().astype(np.uint8)


def jpeg_compress(images: np.ndarray, quality: int) -> np.ndarray:
    """JPEG 压缩后再解码，返回 float32 NHWC [0,1]。

    quality: 0-100，越低压缩越狠、扰动破坏越强（也越可能损害干净精度）。
    """
    images = np.asarray(images, dtype=np.float32)
    single = images.ndim == 3
    if single:
        images = images[None, ...]
    out = []
    for img in images:
        u8 = _to_uint8(img)
        pil = Image.fromarray(u8, mode="RGB")
        buf = io.BytesIO()
        pil.save(buf, format="JPEG", quality=int(quality))
        buf.seek(0)
        dec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32) / 255.0
        out.append(dec)
    res = np.stack(out)
    return res[0] if single else res


def median_filter(images: np.ndarray, kernel_size: int) -> np.ndarray:
    """中值滤波，kernel_size 为奇数（3/5）。返回 float32 NHWC [0,1]。"""
    images = np.asarray(images, dtype=np.float32)
    single = images.ndim == 3
    if single:
        images = images[None, ...]
    out = []
    for img in images:
        u8 = _to_uint8(img)
        pil = Image.fromarray(u8, mode="RGB").filter(
            ImageFilter.MedianFilter(int(kernel_size))
        )
        out.append(np.asarray(pil, dtype=np.float32) / 255.0)
    res = np.stack(out)
    return res[0] if single else res


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    x = rng.random((2, 224, 224, 3)).astype(np.float32)
    for q in (90, 75, 50, 30):
        y = jpeg_compress(x, q)
        print(f"jpeg q={q}: shape={y.shape} dtype={y.dtype} "
              f"range=[{y.min():.3f},{y.max():.3f}]")
    for k in (3, 5):
        y = median_filter(x, k)
        print(f"median k={k}: shape={y.shape} dtype={y.dtype} "
              f"range=[{y.min():.3f},{y.max():.3f}]")
    print("preprocess self-test OK")
