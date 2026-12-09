# 交接给 C：对抗样本与防御评估接口

B 部分的攻击已跑完，结果全部在本仓库。**C 不需要修改 B 的代码**，直接读下面
的产物即可开展防御（3-model vote / JPEG / median filter）与综合评估。

## 一句话

`results/adversarial_examples.npz` 一个文件就够：里面是 8 张测试图的原图与
对应对抗样本（float32，未量化），按 `ids` 一一对齐。C 把它喂给防御模型，
比较"无防御 / 有防御"下的准确率即可。

## 1. 对抗样本（主要交付物）

```python
import numpy as np
d = np.load("results/adversarial_examples.npz", allow_pickle=True)
ids      = d["ids"]          # (8,) 图像ID，如 dog_00 / cat_04
clean    = d["clean"]        # (8,224,224,3) float32 [0,1] 原图
adv      = d["adversarial"]  # (8,224,224,3) float32 [0,1] 对抗图
y_true   = d["true_labels"]  # (8,) 真实标签：0=猫/normal, 1=狗/violating
y_target = d["target_labels"]# (8,) 攻击目标类（狗图为0=normal，即 dodging）
```

- 数组 **NHWC、float32、值域 [0,1]**，与 `predict_fn` 的输入格式一致。
- `clean[i]` 与 `adv[i]` 逐行对应同一个 `ids[i]`，可直接配对。
- 这是攻击产生的**原始浮点样本**，没有经过 uint8 量化；不要用
  `results/success_cases/*.png` 做评估——那些只是展示用的量化图，且只存了前 6 张。
- 文件由 `scripts/run_attack.py` 每次重跑自动生成，路径在
  `configs/attack_config.json` 的 `output.adversarial_bundle`。

## 2. 配套结果表与指标

- `results/per_image_results.csv`：逐图明细，列含
  `image_id / true_label / orig_pred / evaluable / target_label /
  adversarial_label / success / queries / init_queries / l2 / l2_normalized / linf / l0`。
- `results/summary.json`：汇总。两个口径——
  - `dodging`：**狗→猫（violating→normal）主口径**，4 张，成功 4/4；
  - 顶层：全部 8 张的完整口径，成功 8/8。
- `runs/baseline/metrics.json`：当前干净模型指标，**test_acc = 1.0**。

## 3. 评估协议建议（与 B 对齐）

1. 用**同一划分**：`splits/test.csv`，seed 42，train/val/test = 38/8/8。
   `data/test/` 的 8 张与上述 npz 的 `ids` 一一对应。
2. 干净基线用当前模型（`model/model_wrapper.py:predict_fn`，test 1.0），
   不是早期 0.5 基线（已归档在 `archive/baseline_0.5/`）。
3. 防御评估以 `y_target` 为"攻击想达到的类"：报告"防御后仍被判成 `y_target`
   的比例"即绕过成功率；主结果看狗图（`y_true==1` 且 `y_target==0`）子集。
4. 可汇报：干净准确率、攻击成功率、防御后成功率、每张图平均查询数。

## 4. 口径说明（重要）

- **目标类已固定**：B 的攻击是 targeted dodging，狗图目标类固定为 normal(猫)，
  与 PPT 的 GOAL 一致；二分类下"判成猫"与"翻转狗的预测"等价。
- **L∞ 预算已放宽**：1000 次查询是硬上限，但扰动不设 $L_\infty\le 8/255$ 硬约束。
  实测成功样本 L∞ 均值 0.337（≈86/255）。因此防御评估**不要假设**对抗样本落在
  8/255 内，直接用上面导出的真实样本。依据见 `report/B_attack_method.md` 2.3 节。
- 样本量仅 8 张（狗 4 张），成功率的统计意义有限，报告里请表述为
  "在所测样本上 100% 成功"，不要泛化。

## 5. C 需要交付回仓库的东西（建议）

- 防御实现：如 `defense/ensemble.py`、`defense/preprocess.py`；
- 防御评估结果：`results/defense_results.csv`；
- 综合评估章节：`report/C_defense_and_eval.md`（最终格式由 C 统一）。

B 的目录（`src/`、`scripts/`、`configs/`、`results/`、`report/B_attack_method.md`）
保持不变即可，C 在自己的新目录里工作，不会冲突。
