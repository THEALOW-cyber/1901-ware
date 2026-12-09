# A 的原始训练脚本

这三个文件是 A 交付的原始数据/训练流水线，按原样保留（未修改），
作为"A 负责数据与模型"这一模块的人工痕迹：

| 文件 | 作用 |
|---|---|
| `clean.py` | 数据清洗：校验图片、去损坏/重复、修正标签，产出 `output/clean_index.csv` 等 |
| `split.py` | 分层随机划分 train/val/test（7:1.5:1.5，seed 42），产出 `splits/*.csv` |
| `train_cnn.py` | 训练 CNN：torchvision ResNet-18，ImageNet 预训练 + 冻结 backbone，224×224 |

基线模型 `weights/best.pt`（`runs/baseline_ft/`，test_acc=1.0）即由
`train_cnn.py` 训练得到。复现命令（在 A 的原始目录结构下）：

```bash
python train_cnn.py --splits output/splits --out output/runs/baseline_ft --seed 42 --epochs 50 --freeze 1
```

注意：这些脚本使用 ImageNet 归一化与 224×224 输入，与早期 0.5 基线的
128×128 + [-1,1] 不同。B 的预测封装 `model/model_wrapper.py` 已对齐到新预处理。
