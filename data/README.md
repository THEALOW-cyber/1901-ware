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

## data/test/ —— 测试集（仍缺）

目录已建好但为空。A 尚未提供固定测试集。B 的攻击必须在测试集上做，
不可拿训练集冒充——否则与 A 的干净准确率、C 的防御评估用的不是同一批图片，
三方结论无法公平对比。

## 仍缺的东西（卡点）

- ❌ 训练好的 CNN 权重（`weights/*.pt`）
- ❌ 符合接口契约的 `predict_fn`（见 `docs/interface_contract.md`）
- ❌ 固定测试集与 `splits.json`

因此**目前无法进行真实攻击**：攻击必须向一个模型查询标签，而仓库自带的
`DemoClassifier` 是占位模型，准确率约 52%（随机水平），拿它跑出来的结果没有意义。

## 下一步（需要 A 补齐）

让 A 提供：测试集图片 + 模型权重 + 一个 `predict_fn`（NHWC float32 [0,1] 输入，
整数硬标签输出），然后按 `README.md` 的"切换到真实模型"步骤改配置重跑。

## 若要用回 demo 模式

把 `configs/attack_config.json` 的 `dataset.mode` 设为 `"demo"` 即可，
demo 模式使用合成数据，不受本目录影响。
