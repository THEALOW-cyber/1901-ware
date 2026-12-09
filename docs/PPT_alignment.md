# 期中 PPT 与实际产物的逐项对照

> 对照对象：`AIE1901期中汇报_终版_12min.pptx`（20 页）与当前仓库（B 部分实际产物）。
> 目的：把"PPT 说是这样、仓库实际是这样"的每一处分歧都摆明，标明是**已对齐**、
> **如实记录的差距**、**尚未完成的期末项**，还是**不属 B 范围**，避免答辩时被问住。
> 最后更新：对应 commit 为 B 切换到 A 完整数据集之后的结果（307 张测试、test 0.9805、301/301 攻击成功）。

## 0. 一句话结论

PPT 是**期中规划**，自己在 p9/p10/p14/p16 多处标注 "preliminary"、"values to be re-measured
on the final run"、"planning only"。因此它的数字（91.2% clean、87% ASR、412 queries、L2 5.8、
34%→57% robust）是**规划/初步值**，不是验收标准。当前仓库是**实测值**，两者不一致属于正常的
"期中→期末"演进，但下列三类必须说清楚：

1. **威胁模型已完全对齐**：targeted dodging（violating→normal）、label-only、1000 次查询上限——三项与 PPT 一致。
2. **有两处实测比规划更差或更宽，必须主动承认**：查询成本（980.9 vs 412）与扰动预算（未设 L∞≤8/255，实测均值 0.453）。
3. **防御侧（3 模型集成、robust accuracy 34%→57%）在 B 仓库中不存在**，按当前分工归 C；但 PPT p2/p15 把 "baseline / results / ensemble" 写在 B 名下，这处归属需要三人当面确认。

## 1. 威胁模型（PPT p3–p6）——全部对齐

| PPT 说法 | 当前实现 | 判定 |
|---|---|---|
| GOAL：targeted evasion，violating→normal，**明确区别于 untargeted**（p4） | 攻击前固定目标类 $y^\ast$，成功判据 $f(x')=y^\ast$；结果表有 `target_label` 列，狗图即 `target=0`(normal) | **一致** |
| KNOWLEDGE：只知道 top-1 label，无结构/参数/梯度/分数（p4） | `predict_fn` 只返回整数硬标签，攻击代码从不读取 logits | **一致** |
| CONTROL：可改任意像素、可控制查询次数与时机（p5） | 全图逐像素扰动；查询次数显式记录与限流 | **一致** |
| BUDGET：≤1000 queries/image（p5） | 1000 为硬上限，146/151 张 dodging 触顶 | **一致** |
| BUDGET：L∞ ≤ 8/255（p5） | **未施加** L∞ 约束；实测 L∞ 均值 0.453（≈116/255），范围 0.101–0.830 | **不一致**（见 §2.1） |
| BUDGET：每张图数分钟（离线探测）（p5） | 实测单张平均 **9.7 秒**（中位 9.4 s，最大 16 s），远快于预算 | **优于规划** |
| 主攻击：Boundary Attack（decision-based, label-only）（p6, p8） | 完整实现 Boundary Attack（收缩 + 二分定位 + 正交滑动 + 跨类真实图初始化） | **一致** |
| 升级攻击：Square Attack（score-based）（p6, p15） | 未实现 | **未完成**（期末项，且与 label-only 设定存在接口冲突，见 §2.4） |

## 2. 需要主动承认的四处差距

### 2.1 扰动预算：规划 8/255，实际未约束

- 规划：$L_\infty\le 8/255$。
- 实际：dodging 子集 $L_\infty$ 均值 **0.453**（中位 0.455，范围 0.101–0.830），
  即平均单像素最大改动约 116/255，**肉眼可见**。
- 原因：Boundary Attack 以 L2 边界游走为机制，本身不做逐像素裁剪；若每步硬投影到 8/255，
  会破坏游走逻辑，且全部成功率/查询数需重测。
- 处理：**已明确决定放宽**（报告 §2.3 记录了口径与理由），结论相应收窄为
  "仅靠硬标签即可高成功率绕过审核"，而不是"在不可见扰动下绕过"。
- 若必须满足 8/255：需另跑 $L_\infty$ 投影版本作为独立实验，不混入主结果。
  这项工作**尚未做**，评审若追问需坦白。

### 2.2 查询成本：规划 412，实测 980.9——这是真实短板

| 指标 | PPT p10 / p19 | 当前实测（dodging 151 张） |
|---|---|---|
| 攻击成功率 | 87% | **100%**（151/151） |
| 平均查询次数 | 412 | **980.9**（中位 1000，最小 11） |
| 触顶 1000 的比例 | 未说明 | **146/151 = 96.7%** |

高成功率是**用查询预算换来的**：96.7% 的样本把 1000 次预算跑满。
这正好对应 PPT p13 "High query cost" 与 p15 "Cut query cost"，也是期末必须解决的点
（Square Attack / OPT / AHA / 多随机重启）。
报告 §4 与 §6 已如实写明"高成功率与高查询成本并存"，没有把 100% 包装成全面胜利。

### 2.3 数据集与模型：规模、分辨率、结构、划分都与 PPT 规划不同

| 维度 | PPT（p9, p18） | 当前实际 | 说明 |
|---|---|---|---|
| 数据来源 | Kaggle Dogs vs. Cats 25k | 同一数据集，A 实际交付 **2054 张**（清洗后 2053） | 交付子集，非全量 25k |
| 分辨率 | 96×96 | **224×224** | 适配 ImageNet 预训练 ResNet-18 |
| 划分 | 80/20 二划分 | **70/15/15**（train 1438 / val 308 / test 307，seed 42） | 三划分，需 val 做模型选择 |
| 模型 | 简单 CNN，3 个卷积块，从零训练 | **ResNet-18**，ImageNet 预训练 + 冻结 backbone，只训 2 类分类头 | 模型明显更强 |
| 干净准确率 | 91.2%（preliminary） | **98.05%**（301/307；val 99.68%） | 更强 |
| 攻击测试集 | 100 张 held-out 狗图 | **153 张狗图**（151 张可评估） | 更大，正面回应 p13 "Small evaluation set" |

这四项差异**不是 B 能单方面改的**（数据与模型属 A）。B 的处理方式是：全部按实际交付如实报告，
并在报告 §3 写明数据规模、预处理（`Resize(255)+CenterCrop(224)`，离线固化到测试图）与复现方式
（301/307 与 A 报告逐位一致，手写 ResNet18 与标准 torchvision 在 307 张上预测 307/307 相同）。

**对结论的影响需要讲清**：PPT p9 说模型应"strong enough to be believable, weak enough to be a
fair target"。实际模型比规划强得多（98.05% vs 91.2%），按常理应更难攻击，但攻击仍然
301/301 全部成功——所以"威胁真实存在"这个结论**比 PPT 预期的更强**，不是更弱。

### 2.4 Square Attack 的接口冲突（需要三人确认，不是纯实现问题）

- PPT p6 把 Square 定义为 **score-based**（需要预测分数/概率），p8 表格也标 "score-based"。
- 而整个项目的威胁模型是 **label-only**（p4 明确"nothing but top-1 label"）。
- 冲突点：接入 Square 就必须给攻击者开放 score 接口，等于**放宽威胁模型**。
  如果期末矩阵里把 Square 和 Boundary 并列，必须同时说明"Square 是在更弱的威胁假设下评估的"，
  否则会被认为前后不一致。
- 仓库侧的处理：报告 §6.1 已显式标注这一点，列为三人共同确认的口径问题，未擅自实现。

## 3. 属于 C、B 仓库中不存在的部分

| PPT 内容 | 位置 | 当前状态 |
|---|---|---|
| 3 模型集成（CNN / ResNet / VGG）+ 投票或概率平均 | p3, p11, p18 | **无**。仓库只有 A 交付的单个 ResNet-18；CNN 与 VGG 需要另训 |
| JPEG / 中值滤波 预处理防御 | p3, p18 | **无** |
| robust accuracy 从 34%（无防御）升到 57%（集成） | p11, p14, p20 | **无实测**。这是 PPT 的初步值，仓库中没有任何防御结果 |
| 完整攻击-防御矩阵（2 攻击 × 3 防御 × 4 预算） | p15, p16 | **无**。B 只提供攻击侧样本与指标 |

B 对 C 的交付是**可直接使用的对抗样本**（`results/adversarial_bundle/`，301 张，
float32，按 `ids` 对齐，配 `scripts/load_adversarial_bundle.py` 一行加载）与
`results/per_image_results.csv`、`results/summary.json`。交接说明见 `docs/HANDOFF_to_C.md`。

**归属风险（已确认，按 C 负责处理）**：PPT p2 把 p11–14（"Attack table, baseline, results, ensemble"）
划给 Member B，p15 又把 "CNN/ResNet/VGG training + ensemble" 写在 B 名下，而当前三人分工是
C 负责防御与综合评估。两套口径不能同时成立。

> **决定（2026-12-09）**：沿用三人现有分工——**防御、3 模型集成与攻击-防御矩阵归 C**，
> B 只交付攻击侧（对抗样本、逐图指标、方法论章节）。B 不再补做集成实验。
> 若答辩被按 PPT 页码追问，统一回答"ensemble 归 C，结果由 C 汇总"。
> 注意前置条件：仓库中只存在 A 交付的 ResNet-18，**CNN 与 VGG 尚未训练**，
> 需由 C 自行训练，不是临场能补的工作。

## 4. PPT 自身矛盾（不据此修改仓库）

1. **分工自相矛盾**：p2 说 p11–14（Baselines）归 B；p15 说 B 做"CNN/ResNet/VGG training + ensemble
   + Boundary/Square runs"；p18 说"Member B trains the models, Member A builds the attacks"；
   而 p15 又说 A 的 project work 是 "Threat model + Boundary Attack"。同一份 PPT 里 B 既训练模型
   又写攻击，A 既写威胁模型又写攻击。
2. **p2 把 Threat Model 与 Literature 都划给 A**，p15 也是；但 p1 只写 "Member A (Leader) · Member B · Member C"，
   没有职责定义。
3. 上述矛盾属 PPT 制作问题，仓库一律按**用户给定的分工**（A 数据与模型 / B 攻击 / C 防御与评估）组织，
   不按 PPT 的页码归属改代码或改署名。

## 5. 答辩可直接用的三句话

1. "PPT 里的 91.2%、87%、412、L2 5.8 是期中**初步值**，PPT 自己标了 values to be re-measured；
   期末实测是干净 98.05%、ASR 100%（301/301）、平均 980.9 次查询、归一化 L2 0.160。"
2. "我们如实记录了代价：96.7% 的样本把 1000 次查询跑满，且没有施加 L∞≤8/255 的约束，
   实测 L∞ 均值 0.453。所以结论是'仅凭硬标签即可高成功率绕过'，而不是'微小扰动即可绕过'。"
3. "防御侧（3 模型集成、JPEG/中值滤波、robust accuracy）不在 B 的仓库里，
   我们交付的是 301 张可直接评估的对抗样本与逐图指标，矩阵由 C 汇总。"

## 6. 相关文件

- 攻击方法与结果：[`../report/B_attack_method.md`](../report/B_attack_method.md)
- 给 C 的交接：[`HANDOFF_to_C.md`](HANDOFF_to_C.md)
- A→B 接口与交付清单：[`interface_contract.md`](interface_contract.md)
- 逐图结果：`results/per_image_results.csv`；汇总：`results/summary.json`
