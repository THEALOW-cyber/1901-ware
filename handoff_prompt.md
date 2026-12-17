# 对抗训练任务交接（1901-ware 项目 · C 部分防御）

> 你接手的是「猫狗分类模型对抗训练」任务。以下所有产物都已做好，**直接复用，不要重做**。
>
> **获取方式：直接 `git clone https://github.com/THEALOW-cyber/1901-ware.git`，脚本、权重、数据、checkpoint 全部在仓库里。**

## 一、任务目标

在猫狗分类模型（ResNet18）上跑 PGD 对抗训练，提升对对抗样本的鲁棒性，并用「对抗样本绕过率」评估效果。

## 二、背景与已知结果（直接采信，不要重测）

- 模型：ResNet18 二分类（猫/狗），预训练权重 `weights/best.pt`
- 干净测试集准确率：**0.9805**（307 张测试图，在 `data/test/`）
- 攻击方 B 的攻击：PGD 扰动 **eps≈0.405**，产物在 `results/adversarial_bundle/`（part_000~005.npz，共 301 张对抗样本），另有 151 张「狗→猫」dodging 对抗图
- 基线防御评估已完成（结果见 `defense/results/defense_results.json`、`report/C_defense_and_eval.md`）：
  - 无防御绕过率 **100%**
  - JPEG q90 绕过率 **4.98%**
  - TTA 绕过率 **8.97%**
  - 中值滤波最弱

## 三、已有产物（直接复用，均在仓库内）

| 文件/目录 | 用途 |
|---|---|
| 本仓库 | `git clone` 即得：`model/`、`weights/best.pt`、`data/train`(2053张)、`data/test`(307张)、`results/adversarial_bundle/`、`defense/`、`report/`、`scripts/` |
| `defense/_train_adv.py` | 可恢复训练脚本（每 epoch 自动保存 + `--resume` 续训），读中文路径 `data/train` |
| `defense/cloud_train.py` | 单文件自包含训练脚本（内联 ResNet18），读英文路径，适合云平台 |
| `defense/_eval_ckpt.py` | 评估脚本：加载 `defense/checkpoints/adv_trained.pt`，输出 clean_acc / bypass / dodge_bypass |
| `defense/adversarial_training.py` | 交付版训练脚本（供报告引用，不一定要用它跑） |
| `defense/checkpoints/adv_trained.pt` | 已有一份 checkpoint（本地 CPU、eps=0.4、1 epoch 的产物） |

> `cloud_pkg.zip`（84MB 打包：英文路径训练图 + `best.pt` + `cloud_train.py`）**未入库**（GitHub 单文件限 100MB、且与仓库内原始数据重复）。只有在「云平台」场景才需要它，单独索取即可。

## 四、已有初步结论（重要）

eps=0.4 对抗训练 **1 个 epoch** 的评估结果：

- clean_acc = **0.5505**（正常图准确率从 0.98 崩到 0.55 → eps 太大，伤准确率）
- bypass = **0.4186**（对抗绕过率从 100% 降到 42% → 确实有效）

→ 结论：**eps=0.4 能挡攻击，但代价大**。需要继续训练 / 调参找平衡。

## 五、关键参数

- 训练集 2053 张（猫 1028 + 狗 1025），测试集 307 张
- 对抗训练：`eps=0.4  alpha=0.1  pgd-steps=7  bs=16（GPU 可 64）  lr=1e-3  epochs=5~10`
- **只解冻最后一层 fc**（可训练参数 1026 / 11177538），冻结骨干
- 选 eps=0.4 的依据：匹配 B 攻击扰动 0.405

## 六、你要做的步骤

1. 用 GPU 跑对抗训练：本地用 `defense/_train_adv.py`，云平台用 `defense/cloud_train.py`；先跑 eps=0.4 完整 **5~10 个 epoch**
2. 训练完，确保 checkpoint 存到 `defense/checkpoints/adv_trained.pt`（**不覆盖** `weights/best.pt`）
3. 运行 `defense/_eval_ckpt.py` 评估，得到 clean_acc / bypass / dodge_bypass
4. 对比基线（干净 0.9805、绕过 100%），重点看：**clean_acc 能否从 0.55 回升、bypass 能否进一步降**
5. 若 eps=0.4 结果不理想（干净准确率太低），试 **eps=0.1 / 0.2** 对照，或增加 epoch

## 七、环境与约束

- 纯 PyTorch（`model/resnet18.py` 手写，**不依赖 torchvision**）；依赖 torch、numpy、Pillow
- 数据路径：本地是中文（`猫狗/猫`、`猫狗/狗`）；云上已转英文（`cloud_pkg.zip` 里是 `cat/`、`dog/`）
- 脚本已做「自适应定位仓库根」，无论 clone 目录叫 `1901-ware` 还是 `1901-ware-team`、无论脚本在 `defense/` 下还是仓库根都能跑
- checkpoint 只写 `defense/checkpoints/`，**绝不覆盖 `weights/best.pt`**
- 诚实标注：固定样本、非自适应攻击评估；评估完成前不得宣称对抗训练有效
