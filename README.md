# 1901-ware — 猫狗分类：label-only 边界攻击（B 部分）

本仓库包含项目中 **B 部分（黑盒攻击）** 的完整实现：一个只依赖硬标签的
Boundary Attack、逐图结果与查询统计、攻击成功案例、以及论文式方法章节。

> **当前状态：只收到训练集，模型与测试集均未到位。**
> A 提供的 54 张猫狗图片已放入 `data/train/`（28 猫 / 26 狗，MD5 与 A 的清洗清单
> 54/54 匹配）。但其清洗清单路径前缀为 `raw/train\`，确认这是**训练集**，
> 不是测试集。同时**没有模型权重、没有 `predict_fn`、没有 `splits.json`**，
> 因此暂时无法做真实攻击——攻击必须向一个训练好的模型查询标签。
> 仓库自带的占位模型准确率约 52%（随机水平），不能用它出结果。
> 当前 `results/` 与 `report/figures/` 中的数字全部来自合成 demo 数据，
> **不能写进最终实验结果的报告**。等 A 补齐测试集与模型后按下文步骤切换。

## 目录结构

```
1901-ware/
├── README.md                      本文件
├── requirements.txt               依赖
├── configs/
│   └── attack_config.json         数据集 / 模型 / 攻击 / 输出配置
├── src/
│   ├── interface.py               ★ A→B 预测接口契约（必读）
│   ├── boundary_attack.py         ★ label-only Boundary Attack 核心算法
│   ├── metrics.py                  L0 / L2 / L∞ 扰动度量
│   ├── data_utils.py               测试集加载 + demo 数据生成 + 图像保存
│   ├── demo_model.py               ⚠ 占位模型（DEMO ONLY）
│   └── visualize.py                结果图（SVG 图表 + 成功案例 PNG）
├── scripts/
│   └── run_attack.py              ★ 端到端主入口
├── docs/
│   ├── interface_contract.md      给 A 的接口说明：A 需要交付什么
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
│   └── test/                      ★ 测试集仍缺（A 待补）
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

## 切换到 A 的真实模型（正式实验必做）

1. **放数据**：把 A 固定的测试集按 `docs/interface_contract.md` 的布局放进
   `data/test/`（`cat/` 与 `dog/` 两个子目录，或 `manifest.csv`）。
2. **包接口**：让 A 提供一个返回硬标签的预测函数，例如：

   ```python
   # my_model.py  (A 提供)
   import numpy as np
   import torch

   model = load_checkpoint("weights/cnn.pt")   # A 的真实 CNN

   def predict_fn(images: np.ndarray) -> np.ndarray:
       x = torch.from_numpy(images).permute(0, 3, 1, 2).float()
       with torch.no_grad():
           logits = model(x)
       return logits.argmax(dim=1).numpy().astype(np.int64)
   ```

3. **改配置** `configs/attack_config.json`：

   ```json
   "dataset": { "mode": "real", "test_root": "data/test", ... },
   "model":   { "predict_fn": "my_model:predict_fn", "is_demo": false }
   ```

4. **重新运行**主脚本，此时输出才是可写入报告的实验结果。

接口契约的精确定义（形状、 dtype、值域、只返回标签）见
[`docs/interface_contract.md`](docs/interface_contract.md)。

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
