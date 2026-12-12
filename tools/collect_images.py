"""把全部结果图汇总到 image_result/，按 01、02、03... 顺序编号，并生成 discription.txt。"""
import csv
import json
import shutil
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "run01"
DEST = ROOT / "image_result"
SUMMARY = RUN / "summary.csv"
FIGS = RUN / "report_figs"
PLOTS = RUN / "plots"

GROUP_CN = {("real", "angle"): "实拍·角度组",
            ("real", "distance"): "实拍·距离组",
            ("synthetic", "brightness"): "合成·亮度组",
            ("synthetic", "resolution"): "合成·分辨率组",
            ("synthetic", "blur"): "合成·模糊组",
            ("synthetic", "occlusion"): "合成·遮挡组",
            ("real", "negative"): "实拍·负样本",
            ("synthetic", "negative"): "合成·负样本"}
METRIC_CN = {"inlier_ratio": ("内点率", "按 ratio test 后有效匹配数计算的内点比例"),
             "core_ms": ("核心耗时(ms)", "灰度化+特征提取+匹配+RANSAC+几何校验，单线程，不含 I/O 与绘图"),
             "reproj_norm": ("归一化重投影误差", "内点平均重投影像素误差 / 场景图像对角线"),
             "corner_norm": ("归一化真值角点误差", "四角平均欧氏距离 / 场景对角线（越小越准）"),
             "accepted_rate": ("接受率", "detected 次数 / 重复次数"),
             "gt_pass_rate": ("真值通过率", "角点误差/对角线≤1% 且 IoU≥0.90 的次数 / 重复次数")}
ORDER_CASES = [
    "angle_00_r01", "angle_15_r01", "angle_30_r01", "angle_45_r01", "angle_60_r01",
    "distance_050_r01", "distance_100_r01", "distance_150_r01", "distance_200_r01",
    "distance_300_r01", "negative_r01",
    "target01_brightness_00", "target01_brightness_01", "target01_brightness_02",
    "target01_brightness_03", "target01_brightness_04", "target01_brightness_05",
    "target01_resolution_00", "target01_resolution_01", "target01_resolution_02",
    "target01_resolution_03", "target01_resolution_04",
    "target01_blur_00", "target01_blur_01", "target01_blur_02",
    "target01_blur_03", "target01_blur_04", "target01_blur_05",
    "target01_occlusion_00", "target01_occlusion_01", "target01_occlusion_02",
    "target01_occlusion_03", "target01_occlusion_04", "target01_occlusion_05",
    "target01_occlusion_06", "target01_blank", "target01_noise",
]

ENTRIES = []  # (src_path, title, body_lines)
SECTIONS = []  # (标题, 起始编号, 结束编号)


def section(title, start):
    SECTIONS.append((title, start + 1, len(ENTRIES)))


def imread(path):
    return cv2.imdecode(np.fromfile(Path(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def fmt(v, nd=3):
    if v is None or v == "":
        return "—"
    try:
        f = float(v)
    except ValueError:
        return str(v)
    if not np.isfinite(f):
        return "—"
    return f"{f:.{nd}f}"


def pct(v):
    if v is None or v == "":
        return "—"
    return f"{float(v)*100:.1f}%"


SUMMARY_ROWS = []


def load():
    with SUMMARY.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    SUMMARY_ROWS.extend(rows)
    return {(r["case_id"], r["method"]): r for r in rows}


def add(path, title, body):
    ENTRIES.append((Path(path), title, body))


def fmt_metric(metric, v):
    if metric in ("accepted_rate", "gt_pass_rate", "inlier_ratio"):
        return f"{v*100:.1f}%"
    if metric == "core_ms":
        return f"{v:.0f} ms"
    if metric in ("corner_norm", "reproj_norm"):
        return f"{v:.4f}"
    return f"{v:.2f}"


def curve_line(source, factor, metric, nd=4):
    levels = sorted({float(r["level"]) for r in SUMMARY_ROWS
                     if r["source"] == source and r["factor"] == factor})
    parts = []
    for level in levels:
        vals = []
        for method in ("SIFT", "ORB"):
            v = [float(r[metric]) for r in SUMMARY_ROWS
                 if r["source"] == source and r["factor"] == factor
                 and r["method"] == method and float(r["level"]) == level
                 and r[metric] != ""]
            vals.append(fmt_metric(metric, float(np.median(v))) if v else "—")
        parts.append(f"{level:g} → {vals[0]} / {vals[1]}")
    return "；".join(parts)


def metrics_body(r):
    gid = GROUP_CN.get((r["source"], r["factor"]), f"{r['source']}/{r['factor']}")
    lines = [f"分组：{gid}；等级 level = {r['level']}；重复次数 = {r['repeats']}（统计量为中位数）",
             f"结果状态：{r['status']}（reason = {r['reason'] or '-'}），接受率 = {pct(r['accepted_rate'])}",
             f"特征点：模板 {r['object_keypoints']} / 场景 {r['scene_keypoints']}；"
             f"ratio-test 后有效匹配 = {r['good_matches']}，RANSAC 内点 = {r['inliers']}，"
             f"内点率 = {pct(r['inlier_ratio'])}",
             f"几何：重投影误差 = {fmt(r['reproj_px'],2)} px（归一化 {fmt(r['reproj_norm'],5)}），"
             f"真值四角误差 = {fmt(r['corner_px'],2)} px（归一化 {fmt(r['corner_norm'],5)}），IoU = {fmt(r['iou'],3)}，"
             f"真值通过率 = {pct(r['gt_pass_rate'])}",
             f"耗时：核心 {fmt(r['core_ms'],1)} ms（特征 {fmt(r['feature_ms'],1)} + 匹配 {fmt(r['match_ms'],1)} + "
             f"RANSAC {fmt(r['ransac_ms'],1)}），RANSAC 阈值 = {fmt(r['ransac_threshold_px'],2)} px"]
    return lines


def build():
    rows = load()

    # --- 1. 参考图/模板/数据集/真值 ---
    s0 = len(ENTRIES)
    idx = json.loads((FIGS / "fig_index.json").read_text(encoding="utf-8"))
    figfiles = {entry["file"]: entry for entry in idx}
    for name in ["fig00_reference_gt.png", "fig01_target_template.png",
                 "fig02_dataset_overview.png", "fig03_gt_angle.png", "fig04_gt_distance.png"]:
        e = figfiles[name]
        add(FIGS / name, e["title"], [e["desc"]])
    section("数据与真值", s0)

    # --- 2. 合成控制变量序列 ---
    s0 = len(ENTRIES)
    for name in ["fig05_synthetic_brightness.png", "fig06_synthetic_resolution.png",
                 "fig07_synthetic_blur.png", "fig08_synthetic_occlusion.png"]:
        e = figfiles[name]
        add(FIGS / name, e["title"], [e["desc"]])
    section("合成控制变量序列", s0)

    # --- 3. 匹配流程分解（两案例 × 两算法） ---
    s0 = len(ENTRIES)
    for case, why in [("angle_00_r01", "实拍 0° 基准图（同一目标、同一相机）"),
                      ("target01_blur_04", "合成模糊组 ksize=15，用来展示退化条件下匹配质量下降")]:
        for method in ("SIFT", "ORB"):
            r = rows[(case, method)]
            d = RUN / "cases" / case / method
            base = metrics_body(r)
            add(d / "01_object_keypoints.png", f"{case} / {method}：模板特征点",
                [f"对应 case = {case}（{why}），算法 = {method} 的关键点检测结果（模板 target01.png 一侧）。"
                 f"圆半径与方向反映尺度与主方向；共 {r['object_keypoints']} 个关键点（请求上限 2000）。"] + base)
            add(d / "02_scene_keypoints.png", f"{case} / {method}：场景特征点",
                [f"同一 case 的场景图关键点（{r['scene_keypoints']} 个）。场景约为模板尺度的 0.5~1.5 倍，"
                 "可见特征主要集中在画面与画框纹理处，白墙与亚克力反光区域几乎没有稳定特征。"] + base)
            add(d / "03_good_matches.png", f"{case} / {method}：ratio-test 后的有效匹配",
                [f"BFMatcher KNN(k=2) + ratio=0.75 筛选并对场景索引去重后的全部有效匹配，共 {r['good_matches']} 对。"
                 "黄色连线即参与 RANSAC 的点对；错误匹配在此步仍然存在，需要几何检验剔除。"] + base)
            add(d / "04_inlier_matches.png", f"{case} / {method}：RANSAC 内点",
                [f"绿色连线为 RANSAC 判定为内点的匹配，共 {r['inliers']} 对，内点率 {pct(r['inlier_ratio'])}。"
                 "灰色/未画出的连线是被剔除的外点。此图直接说明“匹配数多”不等于“匹配正确”。"] + base)

    section("匹配流程分解（模板/场景特征点、有效匹配、RANSAC 内点）", s0)

    # --- 4. 每个 case × 算法 的定位图 ---
    s0 = len(ENTRIES)
    for case in ORDER_CASES:
        for method in ("SIFT", "ORB"):
            r = rows.get((case, method))
            if r is None:
                continue
            p = RUN / "cases" / case / method / "05_detection.png"
            if not p.exists():
                continue
            neg = r["expected_present"] == "0"
            head = (f"case = {case}（{GROUP_CN.get((r['source'], r['factor']), r['factor'])}，level={r['level']}），"
                    f"算法 = {method}。")
            if neg:
                head += "负样本：画面中不含该画框目标，正确行为是“不检出”。"
            elif r["status"] == "detected":
                head += ("绿色四边形为算法预测的目标四角（单应矩阵把模板四角投影到场景），"
                         "青色四边形为真值四角，二者应重合。")
            else:
                head += "该样本未被接受（无预测框），图中只有原场景；失败原因见下行 reason。"
            add(p, f"{case} / {method} 定位结果", [head] + metrics_body(r))

    section("各 case × 算法的定位结果", s0)

    # --- 5. 曲线图 ---
    s0 = len(ENTRIES)
    for p in sorted(PLOTS.glob("*.png")):
        stem = p.stem
        metric = next(m for m in METRIC_CN if stem.endswith("_" + m))
        parts = stem[: -(len(metric) + 1)].split("_")
        src, target, factor = parts[0], parts[1], parts[2]
        m_cn, m_desc = METRIC_CN[metric]
        g_cn = GROUP_CN.get((src, factor), f"{src}/{factor}")
        add(p, f"{g_cn} — {m_cn} 曲线",
            [f"横轴为该组的变量等级（角度/距离/亮度系数/分辨率比例/高斯核边长/遮挡面积比），"
             f"纵轴为 {m_cn}，两条曲线分别为 SIFT 与 ORB 在各等级上的中位数。",
             f"指标含义：{m_desc}。数据来源 outputs/run01/summary.csv，由 experiment.py plot 生成。",
             "曲线数值（level → SIFT / ORB）：" + curve_line(src, factor, metric)])

    section("六组变量的对比曲线", s0)

    # --- 6. 汇总图 ---
    s0 = len(ENTRIES)
    for name in ["fig09_summary_core_ms.png", "fig10_summary_inlier_ratio.png",
                 "fig11_summary_accepted_rate.png", "fig12_summary_gt_pass_rate.png",
                 "fig13_negative_rejection.png", "fig14_failure_cases.png",
                 "fig15_success_compare.png"]:
        e = figfiles[name]
        add(FIGS / name, e["title"], [e["desc"]])
    section("汇总柱状图、负样本、失败与成功案例", s0)


def header(env, n):
    lines = [
        "实验3：复杂观测条件下的图像特征匹配 —— 生成图片结果说明",
        "=" * 78,
        f"生成时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"图片目录：{DEST}",
        f"图片总数：{n} 张（文件名 01、02、03 ... 按内容顺序编号）",
        "全部图片均由本项目程序实际运行生成，没有任何手工绘制或编造的结果图。",
        f"运行环境：Python {env['python']} / OpenCV {env['opencv']} / NumPy {env['numpy']} / "
        f"{env['platform']}",
        f"参数：每图 2000 特征，ratio={env['ratio']}，最少匹配 {env['min_matches']}，"
        f"最少内点 {env['min_inliers']}，内点率下限 {env['min_inlier_ratio']}，"
        f"RANSAC 阈值 = {env['ransac_px_per_1000_diagonal']}×场景对角线/1000，"
        f"重复 {env['repeats']} 次取中位数，单线程（cv2.setNumThreads({env['threads']})）。",
        "",
        "读图约定：",
        "  绿色四边形 / 绿色连线 —— SIFT 或 ORB 经单应矩阵给出的预测（目标四角或 RANSAC 内点）",
        "  青色四边形（BGR 255,180,0） —— 已知真值四角",
        "  黄色连线 —— ratio test 后的全部有效匹配；灰色/未画出的为被 RANSAC 剔除的外点",
        "  红色文字 —— 算法状态与拒绝原因（accepted 表示通过全部几何校验）",
        "  — 表示该项无有效值（例如未给出预测时不计算角点误差），不是 0",
        "",
        "阅读顺序（编号区间）：",
        *[f"  {a:02d}-{b:02d}  {t}" for t, a, b in SECTIONS],
        "=" * 78,
        "",
    ]
    return lines


def _replace(dst, src):
    """Windows 上图片预览/杀毒软件可能短暂占用文件，删除/覆盖要重试。"""
    for attempt in range(6):
        try:
            if dst.exists():
                dst.unlink()
            shutil.copy2(src, dst)
            return
        except PermissionError:
            time.sleep(0.5 * (attempt + 1))
    shutil.copy2(src, dst)


def main():
    env = json.loads((RUN / "environment.json").read_text(encoding="utf-8"))
    DEST.mkdir(parents=True, exist_ok=True)
    build()
    lines = header(env, len(ENTRIES))
    keep = set()
    for i, (src, title, body) in enumerate(ENTRIES, start=1):
        dst = DEST / f"{i:02d}.png"
        if src.suffix.lower() == ".png":
            _replace(dst, src)
        else:
            img = imread(src)
            cv2.imwrite(str(dst), img)
        keep.add(dst.name)
        lines.append(f"{i:02d}.png")
        lines.append(f"    标题：{title}")
        lines.append(f"    原始文件：{src.relative_to(ROOT)}")
        for b in body:
            lines.append(f"    {b}")
        lines.append("")
    for stale in DEST.glob("*.png"):
        if stale.name not in keep:
            stale.unlink(missing_ok=True)
    (DEST / "discription.txt").write_text("\n".join(lines), encoding="utf-8")
    print("images:", len(ENTRIES))


if __name__ == "__main__":
    main()
