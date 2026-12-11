# 三方成果归属对照表（A / B / C）

> 目的：A、B、C 的成果现在都在同一个仓库里。本文是**唯一的归属对照表**，
> 一眼说清"哪块是谁做的、哪份文件对应哪个原始交付包"。写报告、答辩、合并
> 三方仓库时以本文为准，避免把 A 的数据/模型和 B 的攻击、C 的防御混为一谈。
>
> 口径版本：2026-12-11。主线数据 = A 最终交付的 **2053 张**（不是早期 54 张）。

---

## 0. 一句话总览

| 成员 | 负责模块 | 在本仓库里的落点 | 原始数据包 |
|---|---|---|---|
| **A** | 数据与基线模型 | `data/`、`splits/`、`weights/`、`runs/`、`training/a_scripts/`、`docs/data_provenance/` | 微信 `repos.zip`（最终版，见 §1） |
| **B** | label-only 黑盒攻击 | `src/`、`scripts/`、`model/`、`configs/`、`results/`、`report/B_attack_method.md`、本仓库主体 | 由 A 的测试集 + 权重生成 |
| **C** | 防御与综合评估 | `defense/`、`report/C_defense_and_eval.md` | 读 A 的权重 + B 的对抗样本 |

三者关系是一条链：**A 产出数据与模型 → B 在该模型上生成对抗样本 → C 用这些样本评估防御**。
B 和 C 都在 A 的同一个 ResNet-18（`weights/best.pt`）上工作，不各自训练新模型。

---

## 1. A 做了什么（以最终版 `repos.zip` 为准）

A 的最终交付包是 2026-12-09 的 `repos.zip`，解压后根目录为 `repos/`。
**逐文件校验：包内脚本与权重和仓库现有文件 md5 完全一致**（见 §4），
说明仓库里的 A 部分就是这份最终交付，不需要再替换。

### 1.1 原始数据与清洗脚本

| zip 内路径 | 仓库内对应 | 内容 |
|---|---|---|
| `repos/clean.py` | `training/a_scripts/clean.py` | 完整性校验 → md5 去重 → pHash 近似去重 → 抽样复核 → 标签修正 |
| `repos/split.py` | `training/a_scripts/split.py` | 分层划分 train/val/test（7:1.5:1.5，seed 42，按文件 md5 排序保证可复现） |
| `repos/train_cnn.py` | `training/a_scripts/train_cnn.py` | 训练脚本：torchvision ResNet-18，ImageNet 预训练 + 冻结 backbone，224×224 |
| `repos/raw/train/{猫,狗}/` | `data/train/猫狗/{猫,狗}/` | 2054 张原始图（清洗前） |
| `repos/output/clean_index.csv` | `docs/data_provenance/clean_index.csv` | 清洗后 2053 张清单（path,label,md5,phash） |
| `repos/output/clean_report.json` / `.txt` | `docs/data_provenance/clean_report.json` / `.txt` | 清洗报告：2054 → 2053 |
| `repos/output/raw_manifest.csv` | `docs/data_provenance/raw_manifest.csv` | 清洗前原始标签清单（2054 条） |
| `repos/output/duplicates_phash.csv` | `docs/data_provenance/duplicates_phash.csv` | pHash 去重明细（删 dog.74，留 dog.180，汉明距离 0） |
| `repos/output/removed_corrupt.csv` / `removed_duplicates.csv` | 同名文件 | 损坏/重复移除明细（均为空） |
| `repos/output/spotcheck_list.csv` | `docs/data_provenance/spotcheck_list.csv` | 抽样人工复核清单（62 条） |
| `repos/output/splits/{train,val,test}.csv` | `splits/{train,val,test}.csv` | 固定划分 1438 / 308 / 307 |
| `repos/output/splits/split_manifest.json` | `splits/split_manifest.json` | seed 42、比例、各类别计数（仓库版把绝对路径改成了相对路径 `output/clean_index.csv`） |

### 1.2 模型与指标

| zip 内路径 | 仓库内对应 | 内容 |
|---|---|---|
| `repos/output/runs/baseline_ft/best.pt` | `weights/best.pt` | **主线权重**，44.8 MB，ResNet-18 冻结 backbone，224×224 |
| `repos/output/runs/baseline_ft/metrics.json` | `runs/baseline/metrics.json` | 主线指标：best_val_acc 0.9968，test_acc **0.9805**（301/307） |
| `repos/output/runs/baseline_ft/log.txt` | （归档于 `docs/data_provenance/training_runs/`） | 训练日志 |
| `repos/output/runs/baseline_ft_2100/best.pt` | 不入库 | 2100 张实验分支，未采用 |
| `repos/output/runs/ft_seed123/`、`ft_seed2024/` | `docs/data_provenance/training_runs/` 存 metrics/log | seed 鲁棒性验证：test_acc 同为 0.9805，主线仍取 seed 42 的 baseline_ft |
| `repos/output/runs/baseline/` | `archive/baseline_0.5/` | **早期小样本基线**：38/8/8，128×128，test_acc 0.5，已归档，不是最终模型 |

### 1.3 A 交付的数据口径（三方统一）

- 原始 2054 张 → 清洗后 **2053 张**（猫 1028 / 狗 1025，平衡比 0.9971），只删了 1 张 pHash 重复图。
- 固定划分：train 1438 / val 308 / test **307**，seed 42。
- 标签：`0 = 猫 = normal`，`1 = 狗 = violating`（全项目统一）。
- 干净准确率：**301/307 = 0.9805**（A 与 B 独立复现一致）。
- 评估预处理：`Resize(255) → CenterCrop(224) → ImageNet normalize`；
  测试图已离线固化成 224×224 PNG，`model/model_wrapper.py` 只做归一化。

---

## 2. B 做了什么（黑盒攻击，本仓库主体）

B 不训练模型，只用 A 的 `predict_fn` 硬标签接口做攻击。

| 路径 | 内容 |
|---|---|
| `src/interface.py` | A→B 的预测接口契约与校验 `validate_predict_fn()` |
| `src/boundary_attack.py` | label-only Boundary Attack 核心（**targeted dodging**：狗→猫，`target_label = 1 - true_label`） |
| `src/metrics.py` | L0 / L2 / 归一化 L2 / L∞ 扰动度量 |
| `src/data_utils.py`、`src/visualize.py`、`src/demo_model.py` | 测试集加载、结果图、占位模型（DEMO ONLY） |
| `model/resnet18.py`、`model/model_wrapper.py` | 模型定义 + `predict_fn`（只做归一化，硬标签输出） |
| `scripts/run_attack.py` | 端到端主入口；显式传 `target_label`，跑完清理旧成功案例图 |
| `scripts/load_adversarial_bundle.py` | 给 C 一键加载分片对抗样本 |
| `configs/attack_config.json` | 真实实验配置（307 张） |
| `configs/attack_config_live.json` | 现场演示配置（6 张真实狗图，约 1 分钟） |
| `results/` | 逐图结果、汇总、成功案例、给 C 的分片对抗样本 bundle |
| `report/B_attack_method.md` | B 的论文式方法章节 |
| `archive/`、`experiments/`、`results_demo/` | B 的历史留痕与诊断实验（非主线结论） |

**B 的结果**：307 张测试，301 张可评估且 301/301 攻击成功；其中狗图 dodging 151/151 成功。
平均查询 980.9 次（96.7% 触顶 1000），扰动 L2 均值 0.160、L∞ 均值 0.453。
口径细节见 `docs/PPT_alignment.md`。

---

## 3. C 做了什么（防御与综合评估）

C 读 A 的权重和 B 的对抗样本，不参与数据清洗，也不重训基线模型。

| 路径 | 内容 |
|---|---|
| `defense/preprocess.py`、`defense/tta.py` | JPEG 压缩、中值滤波、输入变换集成（TTA） |
| `defense/adversarial_training.py` | 对抗训练脚本（仅脚本 + 冒烟自检，未完整训练） |
| `defense/evaluate_defenses.py`、`defense/verify_baseline.py` | 防御评估与基线复核 |
| `defense/results/`、`defense/checkpoints/` | 防御结果数据与临时 checkpoint |
| `report/C_defense_and_eval.md` | C 的论文式防御与评估章节 |

**C 的主要结果**（在 B 的 301 张对抗样本上）：

| 防御 | 干净准确率 | 绕过率 |
|---|---|---|
| 无防御 | 0.9805 | 100% |
| JPEG q90 | 0.9805 | 4.98% |
| TTA | 0.9837 | 8.97% |
| 中值滤波 5×5 | 0.9479 | 38.54% |
| 对抗训练 | 未完整训练 | 待验证 |

---

## 4. md5 校验记录（A 的包 vs 仓库，2026-12-11）

用于证明仓库里的 A 部分就是最终 `repos.zip` 的内容，而非旧版或改写版：

| 文件 | zip 内 md5 | 仓库内 md5 | 一致 |
|---|---|---|---|
| `clean.py` | `f1e12d9efb031658763215f5959e8d3e` | `f1e12d9efb031658763215f5959e8d3e` | ✅ |
| `split.py` | `1789dfd6454c1dbae43a06c1c078e66c` | `1789dfd6454c1dbae43a06c1c078e66c` | ✅ |
| `train_cnn.py` | `a993a59de9e45a28b0aae285b408dbe7` | `a993a59de9e45a28b0aae285b408dbe7` | ✅ |
| `output/runs/baseline_ft/best.pt` | `851c36f879d576e2df2f41bd86899411` | `weights/best.pt` = `851c36f879d576e2df2f41bd86899411` | ✅ |

`split.py` 有一处**有意改动**：zip 里 `source_csv` 是 A 本机的绝对路径
`C:\Users\11238\source\repos\output\clean_index.csv`，仓库版改为相对路径
`output/clean_index.csv`，避免泄露本机路径。脚本逻辑与划分结果未变。

复现校验命令：

```bash
md5sum training/a_scripts/clean.py training/a_scripts/split.py training/a_scripts/train_cnn.py weights/best.pt
```

---

## 5. 容易弄混的四个点（答辩前务必过一遍）

1. **54 张 vs 2053 张**：`docs/data_provenance/` 早期放的是 A 第一版 54 张的清洗清单
   （final_total 54、猫 28/狗 26），**那是历史版本，不是最终数据**。
   最终版 2053 张已放回该目录；54 张版归档在 `archive/subset_54/`。
   报告里所有"2054→2053"的数字以 `clean_report.json` 为准。
2. **baseline 0.5 vs baseline_ft 0.9805**：zip 里的 `runs/baseline/` 是早期 38 张 + 128×128
   的 0.5 基线，已在 `archive/baseline_0.5/`；真正的主线权重是 `runs/baseline_ft/`，
   即仓库的 `weights/best.pt`。`runs/baseline/metrics.json` 这个文件名容易被误解，
   它存的其实是 baseline_ft 的 0.9805 指标（历史命名沿用）。
3. **A 的训练脚本 vs B 的备用脚本**：`training/a_scripts/` 是 A 的原始脚本（主线）；
   `training/train_baseline.py` 是 B 写的迁移学习备用方案（**未被采用**，仅验证有效）。
   别把 B 的备用脚本说成 A 的训练代码。
4. **模型只有一个**：全程只用 A 的 ResNet-18（`weights/best.pt`）一个模型。
   没有 CNN / VGG / 三模型集成；PPT 里若有 "3-model vote (CNN/ResNet/VGG)" 的说法，
   已按降级口径改为"单模型 + 输入变换集成(TTA) + JPEG / 中值滤波 / 对抗训练"，
   变更理由见 `docs/PPT_alignment.md` §3.1。

---

## 6. 合并三方仓库时的建议

本仓库是主线（含 A 的最终交付 + B 的攻击 + C 已推入的 `defense/`）。
C 若 fork 后继续改，只需把 `defense/` 与 `report/C_defense_and_eval.md` 的差异合回来；
A 若补充报告章节，落到 `report/A_data_and_model.md`（当前尚未有人写，是唯一缺口）。
合并时按本文 §0–§3 的归属表核对，不要覆盖他人目录。
