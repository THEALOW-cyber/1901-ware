# 1901-ware — 猫狗分类：label-only 边界攻击（B 部分）

本仓库包含项目中 **B 部分（黑盒攻击）** 的完整实现：一个只依赖硬标签的
Boundary Attack、逐图结果与查询统计、攻击成功案例、以及论文式方法章节。

> **当前状态：A 的全部交付已到位，真实攻击已跑通。**
> A 交付：ResNet-18 权重 `weights/best.pt`、固定划分 `splits/`（38/8/8，seed 42）、
> 干净指标 `runs/baseline/metrics.json`，以及此前的 54 张训练集图片。
> B 按权重还原了模型定义（`model/resnet18.py`）、封装了 `predict_fn`
> （`model/model_wrapper.py`），并把测试划分的 8 张图导出到 `data/test/`。
> `results/` 与 `report/figures/` 已是**真实模型**上的结果；demo 结果备份在
> `results_demo/`。
>
> ⚠ **重要**：A 的模型在测试集上干净准确率只有 **0.5**（8 张 4 对 4 错），
> 与验证集 0.875 差距很大。已独立复现并诊断（三划分 0.632/0.875/0.5，预测不塌缩，
> 属小样本高方差），详见 `docs/NOTES_test_acc.md`。B 侧默认接受 0.5 为基线如实报告。
>
> 🔧 **重训方案已备好**：`training/` 放了可复现的迁移学习训练脚本（补 A 缺失的训练代码）。
> B 自检验证：同样 38 张图，test_acc 可从 0.5 提到 **0.875**（数据见 `training/validation_run/`）。
> 若三人决定重来，由 **A 执行**该脚本产出新权重，再替换 `weights/best.pt` 并让 B/C 同步重跑。
> 详见 `training/README.md`。

## 目录结构

```
1901-ware/
├── README.md                      本文件
├── requirements.txt               依赖
├── configs/
│   ├── attack_config.json         真实实验配置（当前）
│   └── attack_config_demo.json    demo 配置（备份）
├── weights/
│   └── best.pt                    A 的 ResNet-18 权重（43MB）
├── splits/                        A 的固定划分 train/val/test.csv + split_manifest.json
├── runs/baseline/metrics.json     A 的干净指标
├── model/
│   ├── resnet18.py                按权重还原的模型定义
│   └── model_wrapper.py           ★ predict_fn（A→B 接口实现）
├── src/
│   ├── interface.py               ★ A→B 预测接口契约（必读）
│   ├── boundary_attack.py         ★ label-only Boundary Attack 核心算法
│   ├── metrics.py                  L0 / L2 / L∞ 扰动度量
│   ├── data_utils.py               测试集加载 + demo 数据生成 + 图像保存
│   ├── demo_model.py               ⚠ 占位模型（DEMO ONLY）
│   └── visualize.py                结果图（SVG 图表 + 成功案例 PNG）
├── scripts/
│   └── run_attack.py              ★ 端到端主入口
├── training/                      A 的基线重训方案（补 A 缺失的训练代码）
│   ├── README.md                  给 A 的说明：为何重训 / 怎么跑 / B-C 衔接
│   └── train_baseline.py          迁移学习 + 数据增强 + 两阶段微调
├── docs/
│   ├── interface_contract.md      给 A 的接口说明：A 需要交付什么
│   ├── NOTES_test_acc.md          ★ test_acc=0.5 问题分析与全项目影响
│   └── data_provenance/           A 的数据清洗元数据（可复现证据）
├── report/
│   ├── B_attack_method.md         ★ B 负责的论文式报告章节
│   └── figures/                    结果图（demo，运行后生成）
├── results/
│   ├── per_image_results.csv      逐图结果表
│   ├── summary.json               汇总指标
│   └── success_cases/             攻击成功案例（原图 / 对抗图 / 差异）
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

A 只交了权重、没交训练代码。B 按权重键名还原出标准 torchvision ResNet-18
（`model/resnet18.py`，`load_state_dict(strict=True)` 全部键匹配），
并在 `model/model_wrapper.py` 封装成符合契约的 `predict_fn`：
输入 NHWC float32 [0,1]，预处理为 $[0,1]\to[-1,1]$，输出整数硬标签。
该预处理经复现 val=0.875 验证与 A 一致。接口契约见
[`docs/interface_contract.md`](docs/interface_contract.md)。

### 评估方法

只对模型干净预测正确的样本发起攻击（标准协议），模型本来就判错的样本
在逐图表中以 `evaluable=0` 保留但不计入成功率。详见报告第 3.1 节。

## 攻击方法一句话说明

Boundary Attack 是 decision-based 攻击：从一个已被误分类的远点出发，
交替执行「向原图收缩」和「沿决策边界正交滑动」，只用模型返回的硬标签判断
是否仍被误分类，全程不需要梯度、logits 或概率。详见
[`report/B_attack_method.md`](report/B_attack_method.md)。

## 与其他部分的衔接

- **A** 提供：CNN 权重、固定测试划分、硬标签预测接口。
- **B（本仓库）** 提供：攻击代码、逐图结果表、成功案例、攻击方法章节。
- **C** 需要：从 `results/` 取对抗样本，用于「防御前后」对比；综合指标与图由 C 汇总。

报告写作分工：A 写数据与模型，B 写攻击方法（本仓库 `report/`），C 写防御与综合评估，
最后由 C 统一格式，三人共同检查结论。
