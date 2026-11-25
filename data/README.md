# 测试集目录（由 A 填充）

本目录目前为空。A 交付固定测试集后，按以下任一布局放入：

## 布局一：按类别分目录（推荐）

```
data/test/
├── cat/
│   ├── 0001.jpg
│   └── ...
└── dog/
    ├── 0001.jpg
    └── ...
```

## 布局二：manifest 清单

```
data/test/
├── manifest.csv      # 列：path,label   (0=cat, 1=dog)
└── images/
    ├── 0001.jpg
    └── ...
```

然后把 `configs/attack_config.json` 中 `dataset.mode` 改为 `"real"`，
并把 `model.predict_fn` 指向 A 的预测函数。完整要求见 `docs/interface_contract.md`。

注意：这里的划分必须与 A、C 使用的是**同一批**测试图片，不能重新划分，
否则三人的结果无法公平对比。
