# 1901-ware — 猫狗分类：label-only 边界攻击（B 部分）

本仓库包含项目中 **B 部分（黑盒攻击）** 的完整实现：一个只依赖硬标签的
Boundary Attack、逐图结果与查询统计、攻击成功案例、以及论文式方法章节。

> **当前状态：A 已交付完整数据集与最终模型，B 已在其上跑通真实攻击。**
> A 最终交付：完整猫狗数据（清洗后 2053 张）、训练代码
> （`training/a_scripts/` 的 clean/split/train_cnn.py）、最终权重 `weights/best.pt`
> （来自 `runs/baseline_ft`，ResNet-18 迁移学习 + 冻结 backbone，224×224）、
> 固定划分 `splits/`（1438/308/307，seed 42）、干净指标 `runs/baseline/metrics.json`。
> **当前模型 test_acc = 0.9805（301/307）**，B 独立复现一致；A 的 eval 预处理
> `Resize(255)+CenterCrop(224)` 已离线固化到测试数据，攻击直接在模型真实输入上做。
>
> 历史留痕：早期 54 张子集在 `archive/subset_54/`、0.5 基线在
> `archive/baseline_0.5/`、诊断链在 `docs/NOTES_test_acc.md`，
> 作为"发现基线问题→重训→扩数据→升级"工作链的证据。demo 在 `results_demo/`。

## 三方成果归属（先读这个，别弄混）

A、B、C 的成果现在都在本仓库里，完整对照表见 **`docs/OWNERSHIP.md`**。速览：

| 成员 | 负责 | 主要目录 | 原始交付 |
|---|---|---|---|
| **A** | 数据与基线模型 | `data/`、`splits/`、`weights/`、`runs/`、`training/a_scripts/`、`docs/data_provenance/` | 微信 `repos.zip`（脚本+权重与仓库 md5 一致，见归属表 §4） |
| **B** | label-only 黑盒攻击 | `src/`、`scripts/`、`model/`、`configs/`、`results/`、`report/B_attack_method.md` | 基于 A 的测试集与权重生成 |
| **C** | 防御与综合评估 | `defense/`、`report/C_defense_and_eval.md` | 读 A 权重 + B 对抗样本 |

三者是同一条链：**A 出数据与模型 → B 在其上生成对抗样本 → C 用样本评估防御**。
B / C 都只在 A 的**同一个** ResNet-18 上工作，没有另训 CNN / VGG，也没有三模型集成。
早期 54 张的清洗清单已归档到 `archive/subset_54/data_provenance/`，
`docs/data_provenance/` 现为最终版 2053 张——详见归属表 §5「容易弄混的四个点」。

## 目录结构

```
1901-ware/
├── README.md                      本文件
├── requirements.txt               依赖
├── configs/
│   ├── attack_config.json         真实实验配置（当前）
│   └── attack_config_demo.json    demo 配置（备份）
├── weights/
│   └── best.pt                    A 最终 ResNet-18 权重（约43MB，test_acc=0.9805）
├── splits/                        A 的固定划分 1438/308/307（seed 42）
├── runs/baseline/metrics.json     当前干净指标（test_acc=0.9805）
├── model/
│   ├── resnet18.py                ResNet-18 模型定义
│   └── model_wrapper.py           ★ predict_fn（224 + ImageNet 归一化）
├── src/
│   ├── interface.py               ★ A→B 预测接口契约（必读）
│   ├── boundary_attack.py         ★ label-only Boundary Attack 核心算法
│   ├── metrics.py                  L0 / L2 / L∞ 扰动度量
│   ├── data_utils.py               测试集加载 + demo 数据生成 + 图像保存
│   ├── demo_model.py               ⚠ 占位模型（DEMO ONLY）
│   └── visualize.py                结果图（SVG 图表 + 成功案例 PNG）
├── scripts/
│   ├── run_attack.py              ★ 端到端主入口
│   └── load_adversarial_bundle.py 给 C 的一键加载脚本（读分片对抗样本）
├── training/
│   ├── a_scripts/                 ★ A 的原始脚本：clean.py / split.py / train_cnn.py
│   ├── README.md                  重训方案说明与 B-C 衔接
│   ├── train_baseline.py          B 备用的迁移学习脚本（未被采用）
│   └── validation_run/            B 备用脚本的自检数据（0.5→0.875 验证）
├── archive/
│   ├── subset_54/                 ★ 早期 54 张子集留痕：权重 + 8 张测试图 + 结果
│   └── baseline_0.5/              ★ 旧基线留痕：0.5 权重 + 结果 + 当时报告
├── docs/
│   ├── OWNERSHIP.md               ★ A/B/C 成果归属总表（谁做了什么、md5 校验、易混点）
│   ├── interface_contract.md      给 A 的接口说明：A 需要交付什么
│   ├── PPT_alignment.md           ★ 与期中 PPT 逐页对照：哪些对齐、哪些是差距、哪些属 C
│   ├── PRESENTATION_GUIDE.md      ★ 结项展示指南：现场跑什么、展示哪些图、怎么讲
│   ├── HANDOFF_to_C.md            ★ 给 C 的交接说明（对抗样本 + 评估协议）
│   ├── NOTES_test_acc.md          ★ 旧基线 0.5 的诊断记录与重训前后对比
│   └── data_provenance/           A 最终版 2053 张的清洗元数据（54 张旧版在 archive/subset_54/）
├── report/
│   ├── B_attack_method.md         ★ B 负责的论文式报告章节
│   └── figures/                    结果图（demo，运行后生成）
├── results/
│   ├── adversarial_bundle/        ★ 给 C 的对抗样本（分片 npz，float32，含加载脚本）
│   │   └── index.json + part_*.npz
│   ├── per_image_results.csv      逐图结果表
│   ├── summary.json               汇总指标
│   └── success_cases/             攻击成功案例（原图 / 对抗图 / 差异，展示用）
├── data/
│   ├── train/                     A 的完整训练集（2053 张 + manifest.csv）
│   └── test/                      固定测试集 307 张（PNG，离线中心裁剪）
├── results_demo/                  demo 结果备份（非结论）
├── report/figures_demo/           demo 图备份
├── experiments/                   消融与诊断实验（可复现）
│   ├── ablation_adaptive_step.py  自适应步长消融（已尝试，未采纳）
│   ├── ablation_result.json       消融对照数据
│   └── diagnose_model.py          test_acc=0.5 三划分诊断
└── tests/
    └── test_pipeline.py           自检：接口契约 + 攻击有效性
```

## 快速开始

需要 Python 3.10+，依赖 NumPy 与 Pillow（**不需要 PyTorch 就能跑 demo**）：

```bash
pip install -r requirements.txt
PYTHONPATH=. python scripts/run_attack.py --config configs/attack_config.json
PYTHONPATH=. python -m pytest tests/ -q        # 可选：自检
```

运行后会在 `results/` 和 `report/figures/` 生成逐图 CSV、汇总 JSON、查询数柱状图、
扰动散点图和成功案例对照图。

## 复现实验

默认配置 `configs/attack_config.json` 指向 A 的真实模型与固定测试集，
直接运行主脚本即可复现真实结果：

```bash
PYTHONPATH=. python scripts/run_attack.py --config configs/attack_config.json
```

**现场演示用**（真实模型 + 真实狗图，只跑 6 张，约 1 分钟，产物写入独立的
`results_live/`，不污染正式结果）：

```bash
PYTHONPATH=. python scripts/run_attack.py --config configs/attack_config_live.json
```

要跑回 demo（合成数据 + 占位模型），切换到备份配置：

```bash
PYTHONPATH=. python scripts/run_attack.py --config configs/attack_config_demo.json
```

依赖：Python 3.10+、`numpy`、`Pillow`、`torch`（CPU 版即可）。

### A 的模型如何接进来的

A 交齐了完整数据与训练代码（`training/a_scripts/train_cnn.py`），模型是
ImageNet 预训练 + 冻结 backbone 的标准 torchvision ResNet-18，输入 224×224，
在 1438 张训练集上微调。B 在 `model/model_wrapper.py` 封装成符合契约的
`predict_fn`：输入 NHWC float32 [0,1]，内部做 ImageNet 归一化，输出整数硬标签。
关键点：A 的 eval 预处理是 `Resize(255)+CenterCrop(224)+Normalize`，其中前两步
已离线固化到 `data/test/`（PNG 无损），因此 `predict_fn` 只做归一化，攻击扰动
直接作用于模型真实输入。用 B 自己的接口在 307 张测试集上复现出
**301/307 = 0.9805**，与 A 的报告一致（手写 ResNet18 与标准 torchvision 307/307
预测完全一致），证明预处理与模型定义均已对齐。接口契约见
[`docs/interface_contract.md`](docs/interface_contract.md)。

### 评估方法

只对模型干净预测正确的样本发起攻击（标准协议），模型本来就判错的样本
在逐图表中以 `evaluable=0` 保留但不计入成功率。详见报告第 3.2 节。

## 与期中 PPT 的差异

期中 PPT 是规划文档（自标 preliminary / values to be re-measured），与实测的差异已逐页列明：
数据集规模与分辨率、模型结构、查询成本、$L_\infty$ 预算、防御归属。
摘要见报告第 3.1 节，完整对照见 [`docs/PPT_alignment.md`](docs/PPT_alignment.md)。

其中防御侧已决定**降级**：PPT 的"3 模型投票（CNN / ResNet / VGG）"改为"单模型 + 输入变换集成"
与三类防御（JPEG / 中值滤波 / 对抗训练），不再训练 CNN 与 VGG。理由见
`docs/PPT_alignment.md` §3.1。

## 攻击方法一句话说明

Boundary Attack 是 decision-based 的 **targeted** 攻击：攻击前先固定目标类
$y^\ast$（对 violating/狗图即 normal/猫，对应 PPT 的 dodging 目标），从一个
被判成目标类的远点出发，交替执行「向原图收缩」和「沿决策边界正交滑动」，
只用模型返回的硬标签判断是否到达目标类，全程不需要梯度、logits 或概率。
详见 [`report/B_attack_method.md`](report/B_attack_method.md)。

## 与其他部分的衔接

- **A** 提供：分类模型权重（ResNet-18）、固定测试划分（307 张）、硬标签预测接口。
- **B（本仓库）** 提供：攻击代码、逐图结果表、成功案例、攻击方法章节。
- **C** 用 `scripts/load_adversarial_bundle.py` 一行加载全部对抗样本（float32、
  NHWC [0,1]、按 ids 对齐）做「防御前后」对比即可，**无需改动 B 的代码**；
  完整交接说明见 [`docs/HANDOFF_to_C.md`](docs/HANDOFF_to_C.md)。综合指标与图由 C 汇总。

报告写作分工：A 写数据与模型，B 写攻击方法（本仓库 `report/`），C 写防御与综合评估，
最后由 C 统一格式，三人共同检查结论。
