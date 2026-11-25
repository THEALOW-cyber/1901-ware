# 测试集目录

## 当前状态：A 已提供真实图片（2026-11-25）

A 通过微信发来的 `archive.zip` 已解压到本目录：

```
data/test/
├── manifest.csv                 54 行（path,label；0=猫, 1=狗）
└── 猫狗/
    ├── 猫/cat.4001.jpg ... cat.4028.jpg   （28 张）
    └── 狗/dog.4001.jpg ... dog.4026.jpg   （26 张）
```

- 图片总数：**54 张**（猫 28 / 狗 26），全部通过完整性校验，无损坏。
- 编号连续：猫 4001–4028，狗 4001–4026，像是 Kaggle 猫狗数据集的一个子集。
- 尺寸不统一：42 种尺寸，105–500 px；加载器在 `load_test_set()` 中按配置
  `dataset.image_size` 统一 resize（当前默认 32×32）。
- 标签来自目录名，已写入 `manifest.csv`，加载验证通过。

⚠ **重要：压缩包里只有图片，没有以下任何一项：**
- ❌ 训练好的 CNN 权重（`weights/*.pt`）
- ❌ 符合接口契约的 `predict_fn`（见 `docs/interface_contract.md`）
- ❌ 固定划分文件 `splits.json`（无法确认这 54 张是否就是约定的 test 集）

因此**目前无法进行真实攻击**：攻击必须向一个模型查询标签，而仓库自带的
`DemoClassifier` 是占位模型，在这些真实图片上准确率约 52%（随机水平），
拿它跑出来的攻击结果没有意义。

## 下一步（需要 A 补齐）

让 A 提供模型权重和一个 `predict_fn`（NHWC float32 [0,1] 输入，整数硬标签输出），
然后按 `README.md` 的"切换到真实模型"步骤改配置重跑即可。

## 若要用回 demo 模式

`manifest.csv` 的存在会让加载器优先读真实数据。跑 demo 时把
`configs/attack_config.json` 的 `dataset.mode` 设为 `"demo"` 即可，
demo 模式使用合成数据，不受本目录影响。
