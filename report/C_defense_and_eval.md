# C 部分：防御与综合评估

> 作者：C（防御与评估）
> 日期：2026-12-10
> 模型基线：A 交付的 ResNet-18（`weights/best.pt`，test_acc=0.9805）
> 对抗样本：B 交付的 `results/adversarial_bundle/`（301 张，其中 151 张狗图 dodging）

---

## 0. 一句话结论

在 B 交付的 301 张对抗样本（攻击成功率 100%）上，**JPEG 压缩（质量 90）几乎无代价地把绕过率从 100% 降到 4.98%**（dodging 子集 8.61%），干净准确率保持 0.9805 不变；**输入变换集成 TTA** 绕过率 8.97%、干净准确率还略有提升（0.9837）；**中值滤波** 较弱（绕过率 24.9%～38.5%，且 5×5 核明显损伤干净精度）；**对抗训练** 本轮只准备了脚本并冒烟自检通过，**未启动完整训练**，其防御效果待验证。

---

## 1. 交接信息核对（先验证，不盲信）

| 交接声称 | 实测核对 | 结论 |
|---|---|---|
| 基线 test_acc = 0.9805 | 用 `predict_fn` 跑全量 307 张测试集：301/307 = **0.9805** | ✅ 一致 |
| 判错 6 张 ids | dog.152、dog.614、cat.655、cat.689、cat.72、cat.859 | ✅ 与 `summary.json` 的 `skipped_ids` 一致 |
| 对抗样本共 301 张 | bundle 加载 N=301（狗 151、猫 150） | ✅ 一致 |
| 151 张狗图用于 dodging | `y_true==1` 的狗图 = **151**，其 `y_target` 全为 0（猫） | ✅ 一致 |
| 对抗样本攻击成功 | 无防御下 `adv` 被判成 `y_target` 的比例 = **301/301 = 100%** | ✅ 一致 |

- 对抗样本为 float32 NHWC [0,1]，已含 A 的 `Resize(255)+CenterCrop(224)` 离线固化，尺寸 224×224。
- 全量测试集 307 张（狗 153、猫 154），`data/test/images/*.png` 尺寸均为 224×224。
- 二分类下，防御后的「绕过率 bypass」与「恢复率 recovered（判回真实类）」互补：`bypass + recovered = 1`。

核对脚本：`defense/verify_baseline.py`（只读，不改任何文件）。

---

## 2. 防御实现（全部在 A 交付的同一 ResNet-18 上）

四组防御均不改变 `src/`、`scripts/`、`results/` 等已有文件，实现与结果只落在 `defense/`。

| 防御 | 实现文件 | 做法 | 状态 |
|---|---|---|---|
| JPEG 压缩 | `defense/preprocess.py` | 质量因子 90/75/50/30，压缩再解码后推理 | ✅ 已运行 |
| 中值滤波 | `defense/preprocess.py` | 3×3 / 5×5 核（PIL `MedianFilter`），滤波后推理 | ✅ 已运行 |
| 对抗训练 | `defense/adversarial_training.py` | PGD（L∞）生成对抗样本微调，默认只解冻 fc 层 | ⏸ 仅冒烟自检，未训练 |
| 输入变换集成（TTA） | `defense/tta.py` | 16 个视图（多尺度 1.14×/0.875×、5 裁剪、水平翻转）softmax 平均后 argmax | ✅ 已运行 |

统一评估脚本：`defense/evaluate_defenses.py`，结果落 `defense/results/`。

TTA 的 16 个视图具体组成（与 `defense/tta.py` 的 `make_views` 一致）：原图 + 水平翻转（2 个）、放大 1.14× → 中心裁剪 224 + 翻转（2 个）、缩小 0.875× → 反射填充回 224 + 翻转（2 个）、放大到 256 后的 5 裁剪（4 角 + 中心）及其翻转（10 个）；合计 16 个视图，各自推理后 softmax 平均再取 argmax。

---

## 3. 评估结果（真实运行，非估计）

口径（与 `docs/HANDOFF_to_C.md` §3/§5 一致）：
- **干净准确率**：防御后仍判成真实标签的比例（在 307 张干净测试集上）。
- **绕过率 bypass**：对抗样本防御后仍被判成攻击目标类 `y_target` 的比例（越低越有效）。
- **dodging 绕过率**：151 张狗图子集上的绕过率（主结果）。

**评估设定（固定对抗样本，非自适应攻击）**：本评估直接使用 B 已生成的 301 张固定对抗样本（`results/adversarial_bundle/`），把它们喂给各防御后推理比对；**没有**针对 JPEG / 中值滤波 / TTA 重新生成或优化攻击，属于非自适应攻击评估。因此表中绕过率只反映防御对这批固定样本的效果，不代表防御在自适应攻击（针对具体防御重新优化扰动）下的表现。

| 防御 | 干净准确率(307) | 对抗绕过率(301) | dodging 绕过率(151) |
|---|---:|---:|---:|
| baseline（无防御） | 0.9805 | 1.0000 | 1.0000 |
| JPEG q=90 | **0.9805** | **0.0498** | **0.0861** |
| JPEG q=75 | 0.9772 | 0.0797 | 0.1192 |
| JPEG q=50 | 0.9772 | 0.1528 | 0.2053 |
| JPEG q=30 | 0.9642 | 0.1728 | 0.1589 |
| 中值 3×3 | 0.9772 | 0.2492 | 0.4238 |
| 中值 5×5 | 0.9479 | 0.3854 | 0.5430 |
| TTA（16 视图） | **0.9837** | 0.0897 | 0.1722 |

补充（`defense/results/defense_results.json` 中有逐项 `recovered_rate`）：
- JPEG q=90 恢复率 95.02%（dodging 91.39%），且干净准确率零损失。
- TTA 干净准确率 0.9837，比基线 0.9805 高 1 张——软投票平均修正了基线判错的 1 张。
- 中值滤波 5×5 干净准确率跌到 0.9479（损失明显），且绕过率仍高达 54.3%（dodging），性价比最差。

### 观察（如实记录）
- JPEG 质量越低**不一定**单调更好：dodging 绕过率 q50=20.53% > q30=15.89%，但整体绕过率 q30（17.28%）> q50（15.28%）。说明更强压缩在狗图与猫图上的效应方向不同，这是实测值，未做平滑或外推。
- 攻击扰动 L∞ 均值约 0.405（≈103/255，见 `results/summary.json`），远大于常见 8/255 预算——这对下面对抗训练的参数选择是关键前提。

---

## 4. 对抗训练（待验证，本轮未启动完整训练）

`defense/adversarial_training.py` 已就绪，实现 PGD（L∞，默认 eps=8/255≈0.031）微调，默认只解冻 fc 层（与 A 冻结骨干的设置一致），checkpoint 只写 `defense/checkpoints/`，**绝不覆盖 `weights/best.pt`**。

- **冒烟自检已通过**：`py -3.13 defense/adversarial_training.py --smoke` 输出
  `loss=0.6542`、`x_adv range=[0.0118,1.0000]`、`fc.weight.grad=已计算`，即模型加载、PGD 前向+反向、优化步均正常。
- **未做完整训练**，因此**对抗训练后的干净准确率 / 绕过率均待验证**。
- **待验证/需注意**：B 的攻击扰动 L∞ 均值约 0.405，标准 PGD 的 eps=8/255 可能无法覆盖真实攻击幅度；若要有效防御，可能需要调大 eps（如 0.2~0.4）或改用更贴近真实攻击的扰动预算——此为待定假设，未验证。

---

## 5. 复现方法

环境：Python 3.13 + `torch`（CPU 版即可）+ `numpy` + `Pillow`（本机实测 `torch 2.14.0+cpu`、`numpy 2.5.2`、`Pillow 12.3.0`）。

```bash
# 在仓库根目录
# 1) 核对基线（只读）
py -3.13 defense/verify_baseline.py

# 2) 小样本自检（前 20 张）
py -3.13 defense/evaluate_defenses.py --limit 20

# 3) 全量评估（301 对抗 + 307 干净）
py -3.13 defense/evaluate_defenses.py

# 4) 对抗训练冒烟自检（不训练）
py -3.13 defense/adversarial_training.py --smoke

# 5) （未执行）对抗训练完整微调示例
# py -3.13 defense/adversarial_training.py --epochs 5 --eps 0.031 --alpha 0.0078 --pgd-steps 7
```

结果文件：
- `defense/results/defense_results.json`（含逐项指标）
- `defense/results/defense_results.csv`（表格版）

---

## 6. 改动文件清单

只新增/修改了 `defense/` 与 `report/C_defense_and_eval.md`（本文件），**未改动** `src/`、`scripts/`、`results/`、`weights/`、`data/`、`splits/` 等任何已有文件，**未覆盖模型权重**，**未 push**。

新增文件：
- `defense/verify_baseline.py` —— 基线核对（只读）
- `defense/preprocess.py` —— JPEG 压缩 + 中值滤波
- `defense/tta.py` —— 输入变换集成（TTA）
- `defense/adversarial_training.py` —— PGD 对抗训练（仅冒烟自检）
- `defense/evaluate_defenses.py` —— 统一评估
- `defense/results/defense_results.json` / `defense_results.csv` —— 评估结果
- `report/C_defense_and_eval.md` —— 本报告

### 交付与改动范围
以上改动全部为新增文件，零删除、零修改已有文件。交付时已用 `git status` 核对：仅有 `defense/` 与 `report/C_defense_and_eval.md` 两处新增（共 8 个文件），未触及 `src/`、`scripts/`、`results/`、`weights/`、`data/`、`splits/` 等任何已有文件，也未覆盖模型权重、未 push。
