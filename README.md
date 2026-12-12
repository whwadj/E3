# 实验3：复杂观测条件下的图像特征匹配

同一平面目标（装裱画框）在校园/实验楼的实拍角度、距离序列，以及亮度、分辨率、模糊、遮挡
四类人工控制变量实验。SIFT（BFMatcher L2）与 ORB（BFMatcher Hamming）使用完全相同的输入、
ratio test、RANSAC 参数与检测判据，比较匹配数、内点率、核心耗时、重投影误差、已知真值角点
误差、四边形 IoU、接受率与失败情况。

## 1. 目录结构

```text
E3/
├── README.md                     本文件
├── requirements.txt
├── experiment.py                 核心程序：generate / run / plot
├── tests/test_experiment.py      pytest 用例（5 项）
├── tools/
│   ├── annotate.py               半自动真值标注（画框外沿检测 + 亚像素梯度细化）
│   ├── make_figures.py           生成总览/对比图
│   └── collect_images.py         汇总全部结果图到 image_result/ 并写 discription.txt
├── data/
│   ├── real/                     用户实拍原图（未做任何修改/覆盖）
│   │   ├── reference/reference.jpg
│   │   ├── angle/angle_00..60.jpg
│   │   ├── distance/distance_050..300.jpg
│   │   ├── negative/negative_01.jpg
│   │   └── manifest.csv          实拍 manifest（含真值角点）
│   ├── reference/target01.png    由参考图裁出的平面模板 1400×1400
│   └── synthetic/target01/       26 个合成样本 + manifest.csv
├── outputs/                      实验输出（.gitignore 已排除，可由第 4 节命令重建）
│   ├── annotation/               真值标注叠加图（人工复核用）
│   └── run01/                    主实验输出
│       ├── environment.json
│       ├── runs.csv              每次重复的明细
│       ├── summary.csv           每 case×算法 的汇总（中位数）
│       ├── cases/<case>/<method>/{01..05}_*.png + metrics.json
│       ├── plots/                6 组 × 6 指标的曲线图
│       └── report_figs/          总览图、真值图、汇总柱状图、失败案例
└── image_result/                 01.png, 02.png ... + discription.txt
```

- configs/：实验配置
- datasets/：数据集说明，引用现有 data/
- models/：SIFT/ORB 模型接口
- scripts/：数据生成、实验运行、结果绘图脚本
- utils/：配置和文件读写工具

> **未纳入 Git 的内容**：`outputs/`（约 700 MB）与 `image_result/`（约 100 MB）均为脚本产物，
> 已在 `.gitignore` 中排除。克隆后按第 4 节顺序重跑即可完整重建，无需从仓库下载。
> `data/` 下的实拍原图、参考模板与合成样本属于输入数据，已随仓库提供（约 36 MB）。

## 2. 环境

| 项 | 值 |
|---|---|
| Python | 3.12.1 |
| OpenCV | 5.1.0（opencv-python，含 SIFT） |
| NumPy | 2.3.4 |
| Matplotlib | 3.11.2 |
| pytest | 9.2.0 |
| 平台 | Windows 11，单线程（`cv2.setNumThreads(1)`） |

`requirements.txt` 按参考方案写成 `opencv-python-headless>=4.8,<5`；本机实测环境为已安装的
OpenCV 5.1.0，SIFT/ORB/BFMatcher/findHomography 接口与 4.x 一致，5 项 pytest 全部通过。
若要严格复现 4.x，可 `pip install -r requirements.txt` 另建环境，程序无需改动。

统一参数（两种算法完全相同）：每图 2000 特征、ratio=0.75、KNN k=2、场景索引去重、
RANSAC `maxIters=2000`、`confidence=0.995`、阈值 `3×场景对角线/1000` px；
判定要求 ≥10 有效匹配、≥8 内点、内点率 ≥0.40、模板内点凸包覆盖率 ≥0.02、有效凸四边形、
可见面积比 ≥0.25。

## 3. 数据与真值

### 3.1 实拍数据（用户提供，未被修改）

12 张 4080×3072 照片，同一画框目标、同一相机与焦距：

| 组 | 文件 | 实际角度/距离 |
|---|---|---|
| 参考 | `data/real/reference/reference.jpg` | 正面 |
| 角度 | `angle_00/15/30/45/60.jpg` | 0°/15°/30°/45°/60°（约 1.5 m） |
| 距离 | `distance_050/100/150/200/300.jpg` | 0.5/1.0/1.5/2.0/3.0 m（约 0°） |
| 负样本 | `negative_01.jpg` | 走廊与售货机，不含目标 |

角度、距离为用户按拍摄计划标注的数值，未用算法反推、未做插值或修正。
`distance_050` 中画框超出视场（画面只剩画心），因此**不给真值**，作为“目标溢出视场”的
真实失败案例保留。

### 3.2 真值来源

- 合成样本：`getPerspectiveTransform` 的固定四边形，直接作为真值（无标注误差）。
- 实拍样本：`tools/annotate.py` 半自动标注——灰度阈值取连通域 → 最大外轮廓 4 点多边形 →
  用“暗红木框颜色带占比”判据确认是画框外沿 → 回到原尺寸用灰度梯度做亚像素边定位 → 四线求交。
  全部 10 张标注结果已逐张放大目视复核（`outputs/annotation/*_gt.png`）。
  **不使用 SIFT/ORB 的预测作为真值。** 角点不确定度约 ±10 px（4K 图像，≈0.25% 对角线），
  小于判据“角点误差/对角线 ≤1%”。

### 3.3 合成控制变量

以 `target01.png` 为纹理，经固定四边形 `[[180,130],[730,95],[790,610],[145,570]]` 映射到
960×720 场景，每组只改一个变量：亮度 ×0.3~1.5、分辨率 0.125~1.0、高斯核 1~21、
左侧条带遮挡 0~60%（按模板面积计）。另有纯灰、随机噪声两个合成负样本。

## 4. 运行

1) 单元测试（5 项）

```bash
python -m pytest tests -v
```

2) 真值标注 + 参考图裁剪（会重写 data/reference/target01.png 与 data/real/manifest.csv）

```bash
python tools\annotate.py --report
```

3) 合成数据（26 个样本）

```bash
python experiment.py generate --reference data/reference/target01.png --output data/synthetic/target01 --target-id target01
```

4) 主实验（37 个 case，两种算法各 5 次重复）

```bash
python experiment.py run --manifest data/real/manifest.csv data/synthetic/target01/manifest.csv --output outputs/run01 --repeats 5
```

5) 曲线图 + 总览图 + 图片汇总（会重建 image_result/）

```bash
python experiment.py plot --summary outputs/run01/summary.csv --output outputs/run01/plots
python tools\make_figures.py
python tools\collect_images.py
```

约束：`run` 要求输出目录为空，每次重新运行请使用新的目录名（`run02`…）或先删除旧目录，
以免覆盖历史结果。

## 5. 结果概要

测试：`python -m pytest tests -v` → 5 passed（2 个正样本、2 个纯色负样本、1 个批量 CSV/异常路径用例）。
主实验：37 个 case（10 张实拍正样本 + 1 张实拍负样本 + 24 个合成正样本 + 2 个合成负样本）× 2 算法 × 5 次重复
= 370 次测量，明细见 `outputs/run01/runs.csv`，完整表格见 `outputs/run01/summary_tables.md`。

| 指标 | SIFT | ORB |
|---|---|---|
| 正样本接受率 | 33/34 = 97.1% | 30/34 = 88.2% |
| 负样本正确拒绝（3 个 case） | 3/3 | 3/3 |
| 核心耗时中位数（4080×3072 实拍） | 1793 ms | 149 ms |
| 核心耗时中位数（960×720 合成） | 388 ms | 54 ms |
| 内点率中位数（全部 case） | 95.6% | 93.5% |
| 实拍角点误差（画框四角，4K 图像） | 1.8–14.4 px（0.04%–0.28% 对角线） | 2.1–14.3 px（0.04%–0.28% 对角线） |
| 真值通过率（角点≤1% 且 IoU≥0.90） | 全部被接受的 case 均通过 | 全部被接受的 case 均通过 |

分变量结论（同一输入、同一判据）：

- 角度 0°–60°：两算法 5 档全部检出，角点误差从约 7 px（0°）增到约 14 px（60°），内点率始终 >94%；
  说明在 60° 视角内平面单应假设成立。
- 距离 0.5–3.0 m：1.0/1.5/2.0/3.0 m 全部检出，角点误差 1.8–6.3 px；0.5 m 时画框溢出视场，
  两者都因预测四边形面积过大被判 `invalid_area`——这是真实的失败案例，不是参数问题。
- 亮度 ×0.3–1.5：全部检出；×0.3 时 SIFT 场景特征由 1110 降到 377，仍保留 250 个有效匹配。
- 分辨率 0.125–1.0：SIFT 在 120×90 的极端降采样下仍给出 18 个匹配 / 13 个内点并被接受；
  ORB 在 0.125、0.25、0.5 三档分别因 `insufficient_matches`（6、9、9 个匹配）与
  `insufficient_inliers`（4 个内点）失败。
- 模糊（高斯核 1–21）：全部检出；核 21 时 ORB 内点率降到 40%、角点误差 9.9 px，
  SIFT 仍有 84% 内点率、1.2 px 误差。
- 挡 0–60%（模板左侧条带）：全部检出；60% 时 SIFT 仍有 162 个匹配、1.1 px 角点误差，
  ORB 降到 63 个匹配、8.8 px。

速度与精度不预设胜负：ORB 在实拍 4K 图上快约 12 倍，但在低分辨率、强模糊、大遮挡处更早失效；
SIFT 更稳但耗时高一个数量级。以上只对本实验的固定参数（2000 特征、ratio 0.75、RANSAC 3‰ 对角线）成立。

## 6. 图片结果

`image_result/` 内 01.png、02.png … 按内容顺序编号：数据与真值 → 合成控制变量 → 匹配流程分解
→ 每个 case×算法的定位图 → 6 组曲线 → 汇总柱状图与失败/成功案例。每张图的内容、对应 case、
算法状态与关键数字见 `image_result/discription.txt`。

读图约定：绿色 = 算法预测（四边形或 RANSAC 内点），青色 = 已知真值四边形，黄色 = ratio test
后的有效匹配，红色文字 = 状态与拒绝原因，“—” = 无有效值（不是 0）。
