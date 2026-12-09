# 数据目录

## data/train/ —— A 提供的训练集（已就位）

2026-11-25 A 通过微信发来的 `archive.zip`，现放在 `data/train/`：

```
data/train/
├── manifest.csv                 54 行（path,label；0=猫, 1=狗）
└── 猫狗/
    ├── 猫/cat.4001.jpg ... cat.4028.jpg   （28 张）
    └── 狗/dog.4001.jpg ... dog.4026.jpg   （26 张）
```

- 图片总数：**54 张**（猫 28 / 狗 26），全部通过完整性校验，无损坏。
- 编号连续：猫 4001–4028，狗 4001–4026，像是 Kaggle 猫狗数据集的一个子集。
- 尺寸不统一：42 种尺寸，105–500 px；加载时按配置 `dataset.image_size` 统一 resize。
- 标签来自目录名，已写入 `manifest.csv`，加载验证通过。

**确认是训练集**：A 另发的清洗清单 `docs/data_provenance/clean_index.csv` 中，
54 条路径前缀全部是 `raw/train\`，且 54 条 MD5 与这里 54 张图片逐一匹配、
标签全部一致。所以这批是训练集，**不能当测试集用**。

## data/test/ —— 固定测试集（8 张，已就位）

按 A 的 `splits/test.csv` 从训练集导出：猫 4 张（cat_04–07）、狗 4 张（dog_00–03），
配 `manifest.csv`。这 8 张与 A 的干净准确率、C 的防御评估用的是**同一划分**，
三方结论可公平对比。

A 重训后的当前模型在这 8 张上干净准确率为 **1.0**（8/8 全对），因此 8 张全部
满足攻击评估前提。早期 0.5 基线的诊断留在 `docs/NOTES_test_acc.md` 与
`archive/baseline_0.5/`，不作为当前结论。

## A 的交付已齐

- ✅ 训练好的 ResNet-18 权重（`weights/best.pt`）
- ✅ 固定划分（`splits/`，seed 42，38/8/8）
- ✅ 干净指标（`runs/baseline/metrics.json`）
- ✅ `predict_fn`（`model/model_wrapper.py`，B 按权重还原模型定义后封装）

真实攻击已跑通，结果在 `results/`。

## 若要用回 demo 模式

把 `configs/attack_config.json` 的 `dataset.mode` 设为 `"demo"` 即可，
demo 模式使用合成数据，不受本目录影响。
