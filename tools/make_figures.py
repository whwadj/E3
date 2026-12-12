"""生成实验报告用的总览/对比图（全部为英文标注，避免中文字体缺失）。

输入：outputs/run01/summary.csv、outputs/annotation/*.png、data/synthetic/target01
输出：outputs/run01/report_figs/*.png 以及 fig_index.json（供 collect_images.py 使用）
"""
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "run01" / "report_figs"
SUMMARY = ROOT / "outputs" / "run01" / "summary.csv"
FACTORS = {"brightness": [0.3, 0.5, 0.7, 1.0, 1.3, 1.5],
           "resolution": [0.125, 0.25, 0.5, 0.75, 1.0],
           "blur": [1, 3, 5, 9, 15, 21],
           "occlusion": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}
GROUPS = [("real", "angle", "viewing angle (deg)"),
          ("real", "distance", "distance (m)"),
          ("synthetic", "brightness", "brightness factor"),
          ("synthetic", "resolution", "resolution scale"),
          ("synthetic", "blur", "Gaussian kernel size"),
          ("synthetic", "occlusion", "occluded template area")]
INDEX = []


def imread(path):
    return cv2.imdecode(np.fromfile(Path(path), dtype=np.uint8), cv2.IMREAD_COLOR)


def add(path, title, desc):
    INDEX.append({"file": str(path.relative_to(OUT)), "title": title, "desc": desc})


def load_rows():
    with SUMMARY.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    try:
        return float(v) if v not in ("", None) else None
    except ValueError:
        return None


def labels_for(factor, level):
    if factor == "brightness":
        return f"x{float(level):.1f}"
    if factor == "resolution":
        return f"scale {float(level):.3f}"
    if factor == "blur":
        return f"ksize {int(float(level))}"
    if factor == "occlusion":
        return f"{float(level)*100:.0f}% occluded"
    return str(level)


def fig_reference():
    p0 = ROOT / "outputs" / "annotation" / "reference_gt.png"
    img = imread(p0)
    h, w = img.shape[:2]
    s = 900.0 / w
    img = cv2.resize(img, (900, int(h * s)), interpolation=cv2.INTER_AREA)
    fig, ax = plt.subplots(figsize=(6.5, 6.5 * h / w), dpi=150)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title("reference.jpg: detected frame quad (green) and corner order 0-3", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    p = OUT / "fig00_reference_gt.png"
    fig.savefig(p); plt.close(fig)
    add(p, "参考图与画框四角（真值来源）",
        "正面参考照片 reference.jpg（4080×3072）。绿色四边形为半自动检测出的画框外沿，"
        "0/1/2/3 依次为左上、右上、右下、左下。该四边形经透视裁剪得到模板 target01.png，"
        "同时确定实拍各图中真值角点的对应关系。检测判据见 tools/annotate.py：暗红木框颜色带占比 > 0.45。")


def fig_template():
    img = imread(ROOT / "data" / "reference" / "target01.png")
    fig, ax = plt.subplots(figsize=(6, 6), dpi=150)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    ax.set_title("reference template target01.png (1400x1400)\n"
                 "frame plane cropped from the frontal photo", fontsize=10)
    ax.set_xticks([]); ax.set_yticks([])
    fig.tight_layout()
    p = OUT / "fig01_target_template.png"
    fig.savefig(p); plt.close(fig)
    add(p, "参考模板 target01.png",
        "由正面参考照片 reference.jpg 中检测到的画框外沿四边形做透视裁剪得到的 1400×1400 模板；"
        "四条边即真值角点对应的物理边。SIFT/ORB 都在此模板上提取特征。")


def fig_dataset():
    shots = [("data/real/reference/reference.jpg", "reference (frontal, cropped to template)"),
             ("data/real/angle/angle_00.jpg", "angle 0 deg"),
             ("data/real/angle/angle_15.jpg", "angle 15 deg"),
             ("data/real/angle/angle_30.jpg", "angle 30 deg"),
             ("data/real/angle/angle_45.jpg", "angle 45 deg"),
             ("data/real/angle/angle_60.jpg", "angle 60 deg"),
             ("data/real/distance/distance_050.jpg", "distance 0.5 m"),
             ("data/real/distance/distance_100.jpg", "distance 1.0 m"),
             ("data/real/distance/distance_150.jpg", "distance 1.5 m"),
             ("data/real/distance/distance_200.jpg", "distance 2.0 m"),
             ("data/real/distance/distance_300.jpg", "distance 3.0 m"),
             ("data/real/negative/negative_01.jpg", "negative sample (no target)")]
    fig, axes = plt.subplots(3, 4, figsize=(13, 10), dpi=130)
    for ax, (rel, label) in zip(axes.ravel(), shots):
        img = imread(ROOT / rel)
        h, w = img.shape[:2]
        s = 420.0 / w
        img = cv2.resize(img, (420, int(h * s)), interpolation=cv2.INTER_AREA)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(label, fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle("real capture set: same framed artwork, fixed camera, 4080x3072 each", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    p = OUT / "fig02_dataset_overview.png"
    fig.savefig(p); plt.close(fig)
    add(p, "实拍数据集总览",
        "本次实验使用的全部实拍照片（12 张，均为 4080×3072，同一画框目标、同一相机与焦距）。"
        "第一行为正面参考图及 0°/15°；第二行为 30°/45°/60° 与 1.0 m；第三行为 1.5/2.0/3.0 m 与负样本。"
        "0.5 m 距离照片（见数据集中的 distance_050）中目标超出视场，只有画面部分，不含完整画框。")


def fig_gt(kind):
    if kind == "angle":
        names = ["angle_00_r01", "angle_15_r01", "angle_30_r01",
                 "angle_45_r01", "angle_60_r01"]
        title = "manual GT corners - viewing angle set (0,15,30,45,60 deg)"
        fname = "fig03_gt_angle.png"
        desc_txt = "角度组 5 张实拍图的真值角点标注（绿色四边形，数字 0-3 依次为左上/右上/右下/左下）。"
    elif kind == "distance":
        names = ["distance_050_r01", "distance_100_r01", "distance_150_r01",
                 "distance_200_r01", "distance_300_r01"]
        title = "manual GT corners - distance set (0.5, 1.0, 1.5, 2.0, 3.0 m)"
        fname = "fig04_gt_distance.png"
        desc_txt = ("距离组 5 张实拍图的真值角点标注。0.5 m 那张画框不完整（目标溢出视场），"
                    "按规则不给真值，图中仅标注“no GT”；其余 4 张给出画框外沿四角。")
    fig, axes = plt.subplots(1, 5, figsize=(16, 5.6), dpi=130)
    for ax, name in zip(axes, names):
        p = ROOT / "outputs" / "annotation" / f"{name}_gt.png"
        img = imread(p)
        h, w = img.shape[:2]
        s = 520.0 / w
        img = cv2.resize(img, (520, int(h * s)), interpolation=cv2.INTER_AREA)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(name.replace("_r01", ""), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = OUT / fname
    fig.savefig(p); plt.close(fig)
    add(p, f"真值角点标注（{'角度组' if kind == 'angle' else '距离组'}）", desc_txt)


def fig_synthetic(factor):
    levels = FACTORS[factor]
    n = len(levels)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.6), dpi=140)
    axes = np.atleast_1d(axes)
    manifest = {}
    with (ROOT / "data" / "synthetic" / "target01" / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            manifest[(row["factor"], float(row["level"]))] = row
    for ax, lv in zip(axes, levels):
        row = manifest[(factor, float(lv))]
        img = imread(row["scene"])
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        gt = np.asarray(json.loads(row["gt_corners"]), np.float32)
        ax.plot(np.append(gt[:, 0], gt[0, 0]), np.append(gt[:, 1], gt[0, 1]),
                color="#00e5ff", lw=1.2, label="GT quad")
        ax.set_title(labels_for(factor, lv), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"synthetic {factor} series (same warp, one factor changed at a time)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    name = {"brightness": "fig05_synthetic_brightness.png",
            "resolution": "fig06_synthetic_resolution.png",
            "blur": "fig07_synthetic_blur.png",
            "occlusion": "fig08_synthetic_occlusion.png"}[factor]
    p = OUT / name
    fig.savefig(p); plt.close(fig)
    add(p, f"合成控制变量序列：{factor}",
        f"用模板 target01.png 经固定四边形透视变换得到的合成场景，只改变 {factor} 一个因素。"
        f"青色四边形是已知的合成真值（getPerspectiveTransform 直接给出，不是算法输出）。"
        f"共 {n} 个等级。")


def fig_summary(rows):
    groups = GROUPS
    metrics = [("core_ms", "median core time (ms)", "fig09_summary_core_ms.png",
                "两种算法的核心耗时中位数（灰度+特征提取+匹配+RANSAC+几何校验，不含 I/O 与绘图）。"),
               ("inlier_ratio", "median inlier ratio", "fig10_summary_inlier_ratio.png",
                "各条件下内点率中位数（内点数/ratio-test 后有效匹配数）。"),
               ("accepted_rate", "detection acceptance rate", "fig11_summary_accepted_rate.png",
                "各条件下算法接受率（detected 次数/重复次数）。"),
               ("gt_pass_rate", "GT pass rate (corner err <=1% diag & IoU>=0.90)", "fig12_summary_gt_pass_rate.png",
                "已知真值时按“角点误差/对角线≤1% 且 IoU≥0.90”判据的真值通过率；无真值样本不计入。")]
    for metric, label, fname, desc_txt in metrics:
        fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
        width = 0.36
        xs = np.arange(len(groups))
        for k, method in enumerate(("SIFT", "ORB")):
            vals = []
            for source, factor, _ in groups:
                v = [num(r[metric]) for r in rows
                     if r["source"] == source and r["factor"] == factor
                     and r["method"] == method and num(r[metric]) is not None]
                vals.append(float(np.median(v)) if v else np.nan)
            ax.bar(xs + (k - 0.5) * width, vals, width, label=method)
        ax.set_xticks(xs)
        ax.set_xticklabels([f"{s}\n{f}" for s, f, _ in groups], fontsize=8)
        ax.set_ylabel(label, fontsize=9)
        ax.set_title(label, fontsize=10)
        ax.grid(axis="y", alpha=.25)
        ax.legend()
        fig.tight_layout()
        fig.savefig(OUT / fname); plt.close(fig)
        add(OUT / fname, f"汇总对比：{label}", desc_txt +
            "横轴为实验分组（real/angle、real/distance 与四组合成控制变量）。")


def fig_negative(rows):
    neg = [r for r in rows if r["factor"] == "negative"]
    labels, sift, orb = [], [], []
    for r in neg:
        key = f"{r['source']}/{r['case_id']}"
        if r["method"] == "SIFT":
            labels.append(key); sift.append(num(r["negative_correct_rate"]) or 0.0)
        else:
            orb.append(num(r["negative_correct_rate"]) or 0.0)
    fig, ax = plt.subplots(figsize=(9, 3.6), dpi=150)
    xs = np.arange(len(labels))
    ax.bar(xs - 0.2, sift, 0.38, label="SIFT")
    ax.bar(xs + 0.2, orb, 0.38, label="ORB")
    ax.set_xticks(xs)
    ax.set_xticklabels([l.split("/")[-1] for l in labels], fontsize=7, rotation=20)
    ax.set_ylabel("correct rejection rate", fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    p = OUT / "fig13_negative_rejection.png"
    fig.savefig(p); plt.close(fig)
    add(p, "负样本正确拒绝率",
        "负样本（画面中不含该画框目标）未被检出即为正确拒绝；检出即为误检。"
        "包含 1 张实拍负样本（走廊/售货机）与 2 张合成负样本（纯灰、随机噪声）。")


def fig_failures(rows):
    fails = [r for r in rows if r["expected_present"] == "1" and r["status"] != "detected"]
    seen = {}
    for r in fails:
        seen.setdefault(r["case_id"], []).append(r)
    items = list(seen.items())[:4]
    if not items:
        return
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), dpi=140)
    axes = axes.ravel()
    for ax, (case_id, recs) in zip(axes, items):
        scene = Path(recs[0]["scene"])
        if not scene.is_absolute():
            scene = ROOT / scene
        img = imread(scene)
        img = cv2.resize(img, (760, max(1, int(760 * img.shape[0] / img.shape[1]))),
                         interpolation=cv2.INTER_AREA)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        ax.imshow(img)
        gt = recs[0]["gt_corners"]
        if gt:
            g = np.asarray(json.loads(gt), np.float32)
            s = 760.0 / imread(scene).shape[1]
            ax.plot(np.append(g[:, 0], g[0, 0]) * s, np.append(g[:, 1], g[0, 1]) * s,
                    color="#00e5ff", lw=1.5)
        reasons = "; ".join(f"{r['method']}: {r['reason']}" for r in recs)
        ax.set_title(f"{case_id}\n{reasons}", fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])
    for ax in axes[len(items):]:
        ax.axis("off")
    fig.suptitle("failures: no accepted homography, cyan = GT quad", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = OUT / "fig14_failure_cases.png"
    fig.savefig(p); plt.close(fig)
    add(p, "失败案例汇总",
        "所有未给出被接受单应（not_detected）的正样本案例：青色为已知真值四边形，图中没有绿色预测框，"
        "标题给出两种算法各自被拒绝的原因（insufficient_matches / insufficient_inliers / invalid_area 等）。"
        "失败不是“误差很大”，而是根本不给预测，因此不计入误差统计。")


def fig_success_case():
    """同一输入下 SIFT 与 ORB 的成功定位对照。"""
    cand = ["angle_00_r01", "target01_brightness_03"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 9), dpi=130)
    for i, case in enumerate(cand):
        for j, method in enumerate(("SIFT", "ORB")):
            p = ROOT / "outputs" / "run01" / "cases" / case / method / "05_detection.png"
            if not p.exists():
                axes[i, j].axis("off"); continue
            img = imread(p)
            h, w = img.shape[:2]
            s = 620.0 / w
            img = cv2.resize(img, (620, int(h * s)), interpolation=cv2.INTER_AREA)
            axes[i, j].imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            axes[i, j].set_title(f"{case} - {method}", fontsize=9)
            axes[i, j].set_xticks([]); axes[i, j].set_yticks([])
    fig.suptitle("accepted localisation: green = prediction, cyan = GT", fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    p = OUT / "fig15_success_compare.png"
    fig.savefig(p); plt.close(fig)
    add(p, "成功案例对照（SIFT vs ORB，同一输入）",
        "上排为实拍 0° 基准图，下排为合成亮度 1.0 基准；左列 SIFT、右列 ORB。"
        "绿色为算法预测的四角与四边形，青色为已知真值四边形，两者应几乎重合。")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    fig_reference()
    fig_template()
    fig_dataset()
    fig_gt("angle")
    fig_gt("distance")
    for factor in FACTORS:
        fig_synthetic(factor)
    fig_summary(rows)
    fig_negative(rows)
    fig_failures(rows)
    fig_success_case()
    (OUT / "fig_index.json").write_text(json.dumps(INDEX, ensure_ascii=False, indent=1),
                                        encoding="utf-8")
    print("figures:", len(INDEX))


if __name__ == "__main__":
    main()
