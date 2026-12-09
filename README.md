# 1901-ware — 猫狗分类：label-only 边界攻击（B 部分）

本仓库包含项目中 **B 部分（黑盒攻击）** 的完整实现：一个只依赖硬标签的
Boundary Attack、逐图结果与查询统计、攻击成功案例、以及论文式方法章节。

> **当前状态：A 已重训模型，全部交付到位，B 已在新模型上跑通真实攻击。**
> A 交付：训练代码（`training/a_scripts/` 的 clean/split/train_cnn.py）、
> 重训权重 `weights/best.pt`（迁移学习 + 冻结 backbone，224×224）、
> 固定划分 `splits/`（38/8/8，seed 42）、干净指标 `runs/baseline/metrics.json`。
> **新模型 test_acc = 1.0**（旧基线 0.5 已备份到 `archive/baseline_0.5/`）。
> B 已独立复现 1.0（val 8/8、test 8/8），把 `predict_fn` 对齐到新预处理
> （224 + ImageNet 归一化），并据此重跑攻击、刷新 `results/`。
>
> 早期 0.5 基线的分析与诊断保留在 `docs/NOTES_test_acc.md` 与
> `archive/baseline_0.5/`，作为"发现基线问题→重训→升级"这条工作链的证据。
> demo 结果备份在 `results_demo/` / `report/figures_demo/`。

## 目录结构

```
1901-ware/
├── README.md                      本文件
├── requirements.txt               依赖
├── configs/
│   ├── attack_config.json         真实实验配置（当前）
│   └── attack_config_demo.json    demo 配置（备份）
├── weights/
│   └── best.pt                    A 重训后的 ResNet-18 权重（43MB，test_acc=1.0）
├── splits/                        A 的固定划分 train/val/test.csv + split_manifest.json
├── runs/baseline/metrics.json     新模型干净指标（test_acc=1.0）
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
│   └── run_attack.py              ★ 端到端主入口
├── training/
│   ├── a_scripts/                 ★ A 的原始脚本：clean.py / split.py / train_cnn.py
│   ├── README.md                  重训方案说明与 B-C 衔接
│   ├── train_baseline.py          B 备用的迁移学习脚本（未被采用）
│   └── validation_run/            B 备用脚本的自检数据（0.5→0.875 验证）
├── archive/
│   └── baseline_0.5/              ★ 旧基线留痕：0.5 权重 + 结果 + 当时报告
├── docs/
│   ├── interface_contract.md      给 A 的接口说明：A 需要交付什么
│   ├── HANDOFF_to_C.md            ★ 给 C 的交接说明（对抗样本 + 评估协议）
│   ├── NOTES_test_acc.md          ★ 旧基线 0.5 的诊断记录与重训前后对比
│   └── data_provenance/           A 的数据清洗元数据（可复现证据）
├── report/
│   ├── B_attack_method.md         ★ B 负责的论文式报告章节
│   └── figures/                    结果图（demo，运行后生成）
├── results/
│   ├── adversarial_examples.npz   ★ 给 C 的对抗样本（8 张原图+对抗图，float32）
│   ├── per_image_results.csv      逐图结果表
│   ├── summary.json               汇总指标
│   └── success_cases/             攻击成功案例（原图 / 对抗图 / 差异，展示用）
├── data/
│   ├── train/                     A 提供的训练集（54 张 + manifest.csv）
│   └── test/                      固定测试集 8 张（按 splits/test.csv 导出）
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

要跑回 demo（合成数据 + 占位模型），切换到备份配置：

```bash
PYTHONPATH=. python scripts/run_attack.py --config configs/attack_config_demo.json
```

依赖：Python 3.10+、`numpy`、`Pillow`、`torch`（CPU 版即可）。

### A 的模型如何接进来的

A 这次交齐了训练代码（`training/a_scripts/train_cnn.py`），模型是
ImageNet 预训练 + 冻结 backbone 的标准 torchvision ResNet-18，输入 224×224，
归一化用 ImageNet mean/std。B 在 `model/model_wrapper.py` 封装成符合契约的
`predict_fn`：输入 NHWC float32 [0,1]，内部做 ImageNet 归一化，输出整数硬标签。
用 B 自己的接口在测试集上复现出 **8/8 = 1.0**，与 A 的报告一致，证明预处理对齐。
接口契约见 [`docs/interface_contract.md`](docs/interface_contract.md)。

### 评估方法

只对模型干净预测正确的样本发起攻击（标准协议），模型本来就判错的样本
在逐图表中以 `evaluable=0` 保留但不计入成功率。详见报告第 3.1 节。

## 攻击方法一句话说明

Boundary Attack 是 decision-based 的 **targeted** 攻击：攻击前先固定目标类
$y^\ast$（对 violating/狗图即 normal/猫，对应 PPT 的 dodging 目标），从一个
被判成目标类的远点出发，交替执行「向原图收缩」和「沿决策边界正交滑动」，
只用模型返回的硬标签判断是否到达目标类，全程不需要梯度、logits 或概率。
详见 [`report/B_attack_method.md`](report/B_attack_method.md)。

## 与其他部分的衔接

- **A** 提供：CNN 权重、固定测试划分、硬标签预测接口。
- **B（本仓库）** 提供：攻击代码、逐图结果表、成功案例、攻击方法章节。
- **C** 直接读 `results/adversarial_examples.npz`（8 张原图+对抗样本，float32，
  NHWC [0,1]，按 ids 对齐）做「防御前后」对比即可，**无需改动 B 的代码**；
  完整交接说明见 [`docs/HANDOFF_to_C.md`](docs/HANDOFF_to_C.md)。综合指标与图由 C 汇总。

报告写作分工：A 写数据与模型，B 写攻击方法（本仓库 `report/`），C 写防御与综合评估，
最后由 C 统一格式，三人共同检查结论。
