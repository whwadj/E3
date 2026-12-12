# 数据集说明

本目录用于保存数据说明。实际图像数据继续存放在项目已有的 `data/` 中，避免复制大文件。

## 数据位置

| 数据 | 路径 | 说明 |
| --- | --- | --- |
| 实拍数据 | `data/real/` | 参考图、角度组、距离组和负样本 |
| 实拍清单 | `data/real/manifest.csv` | 样本路径、实验变量和真值角点 |
| 目标模板 | `data/reference/target01.png` | 从参考图裁剪的平面目标 |
| 合成数据 | `data/synthetic/target01/` | 亮度、分辨率、模糊和遮挡控制变量样本 |
| 合成清单 | `data/synthetic/target01/manifest.csv` | 合成样本路径及精确真值 |

清单字段由 `experiment.py` 中的 `FIELDS` 定义。数据生成入口为：

```powershell
python scripts\generate_dataset.py
```

该命令会写入配置指定的合成数据目录。如需保留现有数据，请先在 `configs/experiment.json` 中设置新的 `synthetic_output`。
