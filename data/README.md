# 数据目录

A 最终交付的完整猫狗数据集（清洗后 **2053 张**），训练/验证/测试按固定划分。
早期 54 张子集已归档到 `archive/subset_54/`。

## 数据来源与清洗

A 的原始包（微信 `repos.zip`）含 2054 张 raw 图（`raw/train/猫`、`raw/train/狗`）。
清洗结果（最终版清单与报告在 `docs/data_provenance/clean_report.json`；
早期 54 张版已归档到 `archive/subset_54/data_provenance/`）：

| 项 | 值 |
|---|---|
| raw 总数 | 2054 |
| 损坏删除 | 0 |
| MD5 重复删除 | 0 |
| pHash 重复删除 | 1 |
| 清洗后 | **2053**（猫 1028 / 狗 1025） |
| 类别平衡比 | 0.9971 |

标签定义与全项目一致：**0 = 猫 = normal，1 = 狗 = violating**。

## data/train/ —— 训练集（2053 张，原始图）

```
data/train/
├── manifest.csv                 2053 行（path,label）
└── 猫狗/
    ├── 猫/  cat.*.jpg            （1028 张）
    └── 狗/  dog.*.jpg            （1025 张）
```

这里是**原始分辨率**图片（A 训练时读取后自行 resize/crop）。B 的攻击不使用训练集，
保留它用于复现 A 的训练与三方对齐。

## data/test/ —— 固定测试集（307 张）

按 A 的 `splits/test.csv`（seed 42，train/val/test = 1438/308/307）导出。

**关键：预处理在离线完成**。A 的评估管线是 `Resize(255) → CenterCrop(224) →
ImageNet 归一化`。前两步（含中心裁剪）在导出时一次性做好，图片以 **PNG 无损**存入
`data/test/images/`（224×224，`manifest.csv` 列出 path,label）。因此 `predict_fn`
只需做归一化，攻击的扰动直接作用于模型真正的输入，不会被二次 resize 打乱。
用 JPEG 有损存储会把准确率从 0.9805 抬到 0.9837（差 1 张），故坚持 PNG。

这 307 张与 A 的干净准确率、B 的攻击结果、C 的防御评估用的是**同一划分**，
三方结论可公平对比。当前模型在其上干净准确率 **301/307 = 0.9805**。

## 划分与指标

- `splits/`：A 的最终划分，train 1438 / val 308 / test 307，seed 42。
- `runs/baseline/metrics.json`：当前干净指标，best_val_acc 0.9968、test_acc 0.9805。
- 权重 `weights/best.pt` 来自 A 的 `runs/baseline_ft`（baseline_ft / ft_seed123 /
  ft_seed2024 三个 seed 在 307 张上均为 0.9805，主线采用 baseline_ft）。

## 若要用回 demo 模式

切换到 `configs/attack_config_demo.json`（合成数据 + 占位模型），输出写入
`results_demo/`，不影响本目录。
