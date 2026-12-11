# 数据清洗元数据（A 提供，最终版 2053 张）

> **归属：A（数据与基线模型）。** 本目录全部来自 A 最终交付包 `repos.zip`
> （2026-12-09）的 `output/`，原样保留，作为数据可复现性的证据，
> 供报告"数据集与预处理"章节引用。**不是模型，也不能代替测试集。**
>
> 三方归属总表见 `docs/OWNERSHIP.md`。

> ⚠ **历史版本提醒**：A 早期第一版只清洗出 54 张（猫 28 / 狗 26），
> 那批清单已移到 `archive/subset_54/data_provenance/`。
> 本目录现在是**最终版 2053 张**（2054 原始 − 1 张 pHash 重复）。
> 报告里的数据口径一律以本目录的 `clean_report.json` 为准。

## 文件说明（均来自 A 最终 `repos.zip` 的 `output/`）

| 文件 | 内容 |
|---|---|
| `clean_report.json` | 清洗汇总（机器可读）：raw 2054 → final 2053，猫 1028 / 狗 1025，平衡比 0.9971 |
| `clean_report.txt` | 同上，人读版 |
| `clean_index.csv` | 清洗后 2053 张的 path / label / md5 / phash（2054 行含表头） |
| `raw_manifest.csv` | 清洗前原始标签清单（2054 张，2055 行含表头） |
| `duplicates_phash.csv` | pHash 近似去重明细：删 `dog.74.jpg`、留 `dog.180.jpg`，汉明距离 0 |
| `removed_corrupt.csv` | 因损坏被移除的图片（空——无损坏图） |
| `removed_duplicates.csv` | 因 md5 重复被移除的图片（空——无 md5 重复图） |
| `spotcheck_list.csv` | 抽样人工复核清单（62 条） |
| `training_runs/` | A 的训练日志与指标：baseline_ft（主线 0.9805）、ft_seed123 / ft_seed2024（seed 鲁棒性 0.9805）、early_baseline_0.5（早期小样本基线，已归档） |

## 关键数字

- 原始 2054 → 清洗后 **2053**（猫 1028 / 狗 1025，平衡比 0.9971）。
- 只删了 1 张：pHash 近似重复（md5 重复 0、损坏 0、标签修正 0）。
- 固定划分：train 1438 / val 308 / test 307，seed 42（见 `splits/`）。
- 标签定义：`0 = 猫 = normal`，`1 = 狗 = violating`。
- 主线模型 test_acc **0.9805**（301/307），权重 `weights/best.pt`（来自 `runs/baseline_ft`）。

## 与仓库图片的关系

- `clean_index.csv` 的 2053 条对应 `data/train/` 下的 2053 张训练图。
- `splits/test.csv` 的 307 条对应 `data/test/images/` 下离线固化的 224×224 PNG，
  是 B 的攻击与 C 的防御评估共用的同一测试集。
- `md5` 列可校验图片未被改动；`phash` 列可查重。

## 可复现提示

原始脚本在 `training/a_scripts/`：`clean.py`（清洗）、`split.py`（划分）、
`train_cnn.py`（训练）。三者与 A 交付包内文件 md5 完全一致，见 `docs/OWNERSHIP.md` §4。
