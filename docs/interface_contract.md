# A → B 接口契约（请 A 严格按此交付）

B 的攻击代码只通过**一个函数**与 A 的模型交互。这是"黑盒 / label-only"的要求：
B 看不到模型结构、权重、梯度，也拿不到概率，只能问"这张图你判成哪一类"。

## 1. 预测函数签名

```python
def predict_fn(images: np.ndarray) -> np.ndarray:
    ...
```

| 项目 | 要求 |
|---|---|
| 输入 `images` | `np.ndarray`，形状 `(N, H, W, 3)`，**NHWC**，dtype `float32`，数值范围 `[0, 1]` |
| 输出 | `np.ndarray`，形状 `(N,)`，**整数** dtype，值为类别编号（本项目 `0=cat, 1=dog`） |
| 内容 | **只返回硬标签（argmax）**，不要返回 softmax 概率或 logits |
| 确定性 | 相同输入必须返回相同输出（模型设为 eval 模式、关闭随机增强） |
| 批处理 | 必须支持任意 `N ≥ 1`；攻击脚本会用 `N=1` 逐张查询 |

仓库 `src/interface.py` 中的 `validate_predict_fn()` 会在运行时自动校验这些约束；
不符合会直接报错，帮助你们在整合前发现问题。

## 2. 数据目录布局（A 提供固定测试集，B 不能改动划分）

方式一（推荐），目录分标签：

```
data/test/
├── cat/
│   ├── 0001.jpg
│   ├── 0002.jpg
│   └── ...
└── dog/
    ├── 0001.jpg
    └── ...
```

方式二，manifest 清单（`path` 相对 `data/test/`）：

```
data/test/manifest.csv
data/test/images/0001.jpg
...
```

`manifest.csv` 内容：

```csv
path,label
images/0001.jpg,0
images/0002.jpg,1
```

固定划分与随机种子由 A 保存（例如 `splits.json`），B 只读取 `test` 部分，
保证 A / B / C 三人的实验用的是**同一批测试图片**。

## 3. A 需要交付的文件清单（给 B 和 C 共用）

- [ ] `weights/cnn.pt`（或等价）— 训练好的干净模型权重
- [ ] `model_wrapper.py` — 定义符合上述签名的 `predict_fn`
- [ ] `data/test/` — 固定的测试集（**仍缺**；目录已建好但为空）
- [ ] `splits.json` — 固定的 train/val/test 划分与随机种子
- [ ] `clean_accuracy.txt` — 干净测试准确率

> 更新 2026-12-08：A 先后发来两批材料，但都**不是测试集或模型**：
> 1. 54 张猫狗图片（编号 cat.4001–4028、dog.4001–4026，尺寸 105–500 px），
>    起初放在 `data/test/`；后根据 A 清洗清单确认路径前缀全是 `raw/train\`，
>    已移入 `data/train/`。
> 2. 清洗元数据 6 个 CSV/TXT（见 `docs/data_provenance/`），其中 54 条 MD5 与
>    上述图片 54/54 匹配，报告显示猫 28 狗 26、无损坏无重复。
>
> 权重 / predict_fn / 测试集 / 划分文件**全部仍缺**，真实攻击不可运行。

## 4. 常见坑

- **布局搞错**：A 用 PyTorch 时张量是 NCHW，必须在 `predict_fn` 里
  `.permute(0, 3, 1, 2)` 转成 NHWC 之前/之后正确处理（见 README 示例）。
- **返回概率**：如果返回 `(N, 2)` 的 softmax，攻击会把它当成标签数组而报错或被
  `validate_predict_fn` 拒绝。务必 `argmax`。
- **数据增强未关**：推理时若还有随机翻转，攻击结果不可复现。设 `model.eval()`。
- **值域不一致**：A 训练时若用 ImageNet 均值方差归一化，归一化必须封装在
  `predict_fn` **内部**，外部接口始终保持 `[0, 1]` 的原始图像值域。
