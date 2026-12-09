# A 部分：基线模型重训方案

> **状态更新（当前结论）**：本文件记录的是早期小样本阶段的诊断与备选方案。
> A 最终交付的是**完整数据集版本**：清洗后 2053 张图、1438/308/307 划分、
> ResNet-18 迁移学习权重（`weights/best.pt`，来自 `runs/baseline_ft`，
> test_acc=**0.9805** on 307 张）、训练代码在 `training/a_scripts/`。
> 主线已切换到该完整版。下方"38 张 / 0.5"是历史起点，不再代表现状；
> B 曾备用的迁移学习脚本 `train_baseline.py` 也未被采用，A 用自己的脚本重训。
> 各阶段历史保留，作为"发现基线问题→重训→扩数据→升级"工作链的证据。

## 为什么需要重训（历史背景）

当前基线 `weights/best.pt` 的 test_acc = **0.5**（随机水平），train/val/test
分别是 0.632 / 0.875 / 0.500。根因不是模型架构，而是**用 ResNet-18（约 1100 万参数）
在仅 38 张训练图上从零训练**，容量远大于数据量，导致无法泛化。
完整诊断见 `docs/NOTES_test_acc.md`。

另外，A 的原始交付清单里**训练代码一直缺失**（只有权重+划分+metrics）。
本目录同时补上这份欠账。

## 改进方案

`train_baseline.py` 保持 A 的**同一划分**（`splits/*.csv`，seed 42，38/8/8），
只改进训练配方：

1. **迁移学习**：用 ImageNet 预训练的 ResNet-18 作 backbone，只把分类头换成 2 类；
2. **数据增强**：随机水平翻转、旋转 ±15°、平移/缩放、颜色抖动，扩充小样本多样性；
3. **两阶段训练**：先冻结 backbone 只训分类头（8 epoch, lr 1e-3），再全网络微调
   （12 epoch, lr 1e-4）；
4. **按验证集准确率选最佳权重**，测试集只评估一次。

这些都是小样本图像分类的标准做法，目的是让报告里的基线数字有意义。

## 怎么跑（A 执行）

```bash
# 首次需要下载 ImageNet 预训练权重（约 45MB），需联网
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

PYTHONPATH=. python training/train_baseline.py
```

输出（格式与 A 现有交付完全一致）：

- `runs/retrained/best.pt` — 标准 ResNet-18 state_dict（B 的 `model/resnet18.py` 可直接加载）
- `runs/retrained/metrics.json` — 字段名与 `runs/baseline/metrics.json` 相同
- `runs/retrained/history.json` — 每 epoch 的 train/val 准确率与损失（可画训练曲线）

> **为什么由 A 来跑**：训练是 A 的模块，也是 A 的人工痕迹。报告里"A 如何训练 CNN"
> 这一节需要 A 能讲清楚训练过程（为什么用迁移学习、增强怎么设、两阶段怎么调）。
> 本脚本把可复现性做足，但最终权重和解释应由 A 产出。

## 重训后 B / C 怎么衔接（无需改代码）

1. **替换权重**：把 `runs/retrained/best.pt` 复制为 `weights/best.pt`
   （先备份旧的到 `weights/best_original.pt`）。
2. **替换指标**：把 `runs/retrained/metrics.json` 复制为 `runs/baseline/metrics.json`。
3. **B 重跑攻击**：

   ```bash
   PYTHONPATH=. python scripts/run_attack.py --config configs/attack_config.json
   ```

   `results/` 会自动刷新为新模型上的真实攻击结果（逐图表、汇总、成功案例、图）。
   因为模型结构未变（仍是标准 ResNet-18），`model/model_wrapper.py` 无需改动。

4. **C 用新基线**：C 的防御评估直接读取新的 `results/` 与 `splits/test.csv`，
   按 `image_id` 对齐样本。

5. **报告同步**：三方把各自章节里的数字更新为新结果，尤其
   `report/B_attack_method.md` 第 4 节和 `docs/NOTES_test_acc.md`。

## 脚本自检结果（B 验证方案有效，非 A 的交付）

B 已把脚本完整跑过一遍，确认流程无 bug、方案确实有效：

| 划分 | 原基线 | 重训后 |
|---|---|---|
| val | 0.875 | 1.000 |
| test | 0.500 | **0.875** |

同样 38 张训练图、同一划分，只是换成迁移学习 + 增强 + 两阶段微调，
test_acc 从随机水平 0.5 提到 0.875。逐 epoch 数据与指标保存在
`training/validation_run/`（metrics.json、history.json），可直接画图。

> **重要**：这次运行的权重**未被保留、也未替换主线基线**，因为训练是 A 的模块、
> 是 A 的人工痕迹。B 跑这一次只为验证"重来值得、脚本可用"。
> 正式模型必须由 A 自己执行上面的命令产出，并写进 A 的报告章节。

## 预期效果

迁移学习 + 增强在 38 张小样本上通常能把 test_acc 从 0.5 提到 0.75 以上，
且 train/val/test 差距缩小。但 8 张测试集的统计粒度仍是 12.5%/张，
**不要过度解读小数点后的差异**——这一点在报告里要如实说明。
