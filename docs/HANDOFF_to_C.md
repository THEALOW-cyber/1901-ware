# 交接给 C：对抗样本与防御评估接口

B 部分的攻击已跑完，结果全部在本仓库。**C 不需要修改 B 的代码**，直接读下面
的产物即可开展防御（JPEG / 中值滤波 / 对抗训练 / 输入变换集成，见 §5）与综合评估。

## 一句话

`results/adversarial_bundle/` 一个目录就够：里面是测试集上所有成功攻击的原图与
对应对抗样本（float32，未量化），按 `ids` 一一对齐。C 把它喂给防御模型，
比较"无防御 / 有防御"下的准确率即可。

## 1. 对抗样本（主要交付物）

**一行加载**（推荐）：

```python
from scripts.load_adversarial_bundle import load_adversarial_bundle
ids, clean, adv, y_true, y_target = load_adversarial_bundle()
# ids      : (N,) 图像ID，如 dog.1 / cat.3（N = 成功攻击数，当前 301）
# clean    : (N,224,224,3) float32 [0,1] 原图
# adv      : (N,224,224,3) float32 [0,1] 对抗图
# y_true   : (N,) 真实标签：0=猫/normal, 1=狗/violating
# y_target : (N,) 攻击目标类（狗图为0=normal，即 dodging）
```

样本分成 `part_000.npz ... part_005.npz` 多个分片（每个约 40MB，绕开 GitHub
单文件 100MB 限制），`index.json` 记录顺序；上面的脚本会自动拼接，不必手动处理。
若想自己读，逻辑见 `scripts/load_adversarial_bundle.py`。

- 数组 **NHWC、float32、值域 [0,1]**，与 `predict_fn` 的输入格式一致。
- `clean[i]` 与 `adv[i]` 逐行对应同一个 `ids[i]`，可直接配对。
- 这是攻击产生的**原始浮点样本**，没有经过 uint8 量化；不要用
  `results/success_cases/*.png` 做评估——那些只是展示用的量化图，且只存了前若干张。
- 这些图已是模型真实输入（A 的 `Resize(255)+CenterCrop(224)` 已离线固化），
  C 的防御模型应直接用，不要再 resize/crop。
- 文件由 `scripts/run_attack.py` 每次重跑自动生成，路径在
  `configs/attack_config.json` 的 `output.adversarial_bundle`。

## 2. 配套结果表与指标

- `results/per_image_results.csv`：逐图明细，列含
  `image_id / true_label / orig_pred / evaluable / target_label /
  adversarial_label / success / queries / init_queries / l2 / l2_normalized / linf / l0`。
- `results/summary.json`：汇总。两个口径——
  - `dodging`：**狗→猫（violating→normal）主口径**，151 张，成功 151/151；
  - 顶层：全部 301 张可评估样本的完整口径，成功 301/301。
- `runs/baseline/metrics.json`：当前干净模型指标，**test_acc = 0.9805（301/307）**。

## 3. 评估协议建议（与 B 对齐）

1. 用**同一划分**：`splits/test.csv`，seed 42，train/val/test = 1438/308/307。
   `data/test/` 的 307 张与上述 npz 的 `ids` 一一对应。
2. 干净基线用当前模型（`model/model_wrapper.py:predict_fn`，test 0.9805），
   不是早期基线（已归档在 `archive/baseline_0.5/` 和 `archive/subset_54/`）。
3. 防御评估以 `y_target` 为"攻击想达到的类"：报告"防御后仍被判成 `y_target`
   的比例"即绕过成功率；主结果看狗图（`y_true==1` 且 `y_target==0`）子集。
4. 可汇报：干净准确率、攻击成功率、防御后成功率、每张图平均查询数。

## 4. 口径说明（重要）

- **目标类已固定**：B 的攻击是 targeted dodging，狗图目标类固定为 normal(猫)，
  与 PPT 的 GOAL 一致；二分类下"判成猫"与"翻转狗的预测"等价。
- **L∞ 预算已放宽**：1000 次查询是硬上限，但扰动不设 $L_\infty\le 8/255$ 硬约束。
  实测成功样本 L∞ 均值 0.405（≈103/255，dodging 子集 0.453）。因此防御评估
  **不要假设**对抗样本落在 8/255 内，直接用上面导出的真实样本。依据见
  `report/B_attack_method.md` 2.3 节。
- 测试规模为 307 张（dodging 主口径 151 张狗图），远大于早期 8 张子集，
  统计意义充分；仍建议如实表述为"在 301 张可评估样本上 100% 成功"。

## 5. 防御方案（已决定：不用 3 模型集成）

期中 PPT 写的是 "3 模型投票（CNN / ResNet / VGG）"。**期末降级为单模型 + 输入变换集成**，
原因与完整记录见 `docs/PPT_alignment.md` §3.1。结论是：**不需要再训练 CNN 与 VGG**，
所有防御都在 A 交付的 ResNet-18 上做。要实现的四组防御：

| 防御 | 做法 | 说明 |
|---|---|---|
| JPEG 压缩 | 质量因子扫 90 / 75 / 50 / 30，压缩后再推理 | 破坏对抗扰动的精细结构 |
| 中值滤波 | 3×3 / 5×5 核，滤波后再推理 | 抑制高频扰动 |
| 对抗训练 | 在 ResNet-18 上用 PGD 生成对抗样本微调（可只解冻最后一层） | 唯一真正改变模型的防御 |
| 输入变换集成（TTA） | 同一张图做多尺度 / 多裁剪 / 水平翻转，各推理后投票 | 替代"3 模型投票"的多样性来源，无需训练新模型 |

评估时对每组防御都报两个数：**干净样本准确率**（防御不能把正常图判错）和
**对抗样本的绕过率**（`adversarial` 被判成 `y_target` 的比例）。只报后者会掩盖防御的代价。

## 6. C 需要交付回仓库的东西（建议）

- 防御实现：如 `defense/preprocess.py`（JPEG / 中值滤波）、`defense/tta.py`（输入变换集成）、
  `defense/adversarial_training.py`；
- 防御评估结果：`results/defense_results.csv`；
- 综合评估章节：`report/C_defense_and_eval.md`（最终格式由 C 统一）。

B 的目录（`src/`、`scripts/`、`configs/`、`results/`、`report/B_attack_method.md`）
保持不变即可，C 在自己的新目录里工作，不会冲突。
