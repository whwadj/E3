# -*- coding: utf-8 -*-
import csv, shutil
from pathlib import Path
import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path("C:/Users/25681/Desktop/EXE/E3")
SUMMARY = ROOT / "outputs" / "run01" / "summary.csv"
BASE = ROOT / "image_result" / "04_实拍实验_定位结果"
OUT_TMP = ROOT / "outputs" / "run01" / "combined"
OUT_TMP.mkdir(parents=True, exist_ok=True)

for fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
           "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc"]:
    if Path(fp).exists():
        try:
            font_manager.fontManager.addfont(fp)
            fam = font_manager.FontProperties(fname=fp).get_name()
            plt.rcParams["font.family"] = fam
            print("font:", fam)
            break
        except Exception as e:
            print("font err", fp, e)
plt.rcParams["axes.unicode_minus"] = False

def imread(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)

def load_rows():
    with SUMMARY.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))

REASON_CN = {
    "invalid_area": "目标超出视场（无真值）",
    "insufficient_matches": "匹配数不足",
    "insufficient_inliers": "内点数不足",
    "low_inlier_ratio": "内点率过低",
    "low_coverage": "模板覆盖率过低",
}

def fnum(s):
    s = (s or "").strip()
    if s == "":
        return None
    try:
        return float(s)
    except ValueError:
        return None

def parse_level(factor, label):
    if factor == "angle":
        return float(label.replace("角度", "").replace("度", ""))
    return float(label.replace("距离", "").replace("米", ""))

def find_row(rows, factor, level, method):
    for r in rows:
        if r["factor"] != factor or r["method"] != method:
            continue
        if abs(fnum(r["level"]) - level) < 1e-6:
            return r
    return None

def metric_lines(r):
    gm = r["good_matches"]; inl = r["inliers"]
    ratio = fnum(r["inlier_ratio"])
    lines = [f"匹配 {gm} · 内点 {inl} · 内点率 {ratio*100:.1f}%"]
    corner = fnum(r["corner_px"]); iou = fnum(r["iou"]); ms = fnum(r["core_ms"])
    if corner is not None and iou is not None:
        ms_s = f"{ms:.0f}" if ms is not None else "-"
        lines.append(f"角点误差 {corner:.2f} px · IoU {iou:.3f} · 耗时 {ms_s} ms")
    else:
        reason = (r.get("reason") or "").strip()
        lines.append("拒绝 " + reason + "：" + REASON_CN.get(reason, reason))
    return lines

def scan_folder(folder, factor):
    out = {}
    for f in sorted(folder.glob("*.png")):
        parts = f.stem.split("_")
        if len(parts) >= 3 and parts[2] in ("SIFT", "ORB"):
            lv = parse_level(factor, parts[1])
            out[(lv, parts[2])] = f
    return out

def build(factor, folder, levels, title, row_label_fn):
    rows = load_rows()
    files = scan_folder(folder, factor)
    N = len(levels)
    panel_w = 4.3
    panel_h = panel_w / 1.328
    fig_w = 2 * panel_w + 0.7
    fig_h = N * panel_h + 1.5
    fig, axes = plt.subplots(N, 2, figsize=(fig_w, fig_h), dpi=130)
    axes[0, 0].set_title("SIFT  (BFMatcher NORM_L2)", fontsize=12.5, fontweight="bold", color="#0050b3")
    axes[0, 1].set_title("ORB  (BFMatcher NORM_HAMMING)", fontsize=12.5, fontweight="bold", color="#b35000")
    for r, lv in enumerate(levels):
        for c, method in enumerate(["SIFT", "ORB"]):
            ax = axes[r, c]
            row = find_row(rows, factor, lv, method)
            img_path = files.get((lv, method))
            img = imread(img_path) if img_path else np.full((600, 800, 3), 200, np.uint8)
            ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
            ax.set_xticks([]); ax.set_yticks([])
            if c == 0:
                ax.text(0.02, 0.965, row_label_fn(lv), transform=ax.transAxes,
                        va="top", ha="left", fontsize=12, fontweight="bold", color="#000000",
                        bbox=dict(boxstyle="round,pad=0.35", fc="white", ec="#333333", lw=1.0, alpha=0.9))
            if row is not None:
                lines = metric_lines(row)
            else:
                lines = ["(无数据)"]
            for i, ln in enumerate(lines):
                y = 0.02 + (1 - i) * 0.05
                ax.text(0.5, y, ln, transform=ax.transAxes, ha="center", va="center",
                        fontsize=9.8, color="#000000",
                        bbox=dict(boxstyle="round,pad=0.32", fc="white", ec="#888888", lw=0.8, alpha=0.85))
            if row is not None:
                reason = (row.get("reason") or "").strip()
                if reason == "accepted":
                    tag, color = "accepted", "#0a7d1f"
                else:
                    tag, color = "rejected", "#c00000"
                ax.text(0.985, 0.965, tag, transform=ax.transAxes, ha="right", va="top",
                        fontsize=10, fontweight="bold", color=color,
                        bbox=dict(boxstyle="round,pad=0.3", fc="white", ec=color, lw=1.2, alpha=0.9))
    fig.suptitle(title, fontsize=16, fontweight="bold", y=0.985)
    fig.text(0.5, 0.945,
        "固定参数：每图 2000 特征 | ratio=0.75 | 最少匹配10 / 最少内点8 | 内点率≥0.4 | RANSAC阈值=3×对角线/1000 | 重复5次取中位数 | 单线程",
        ha="center", fontsize=8.8, color="#444444")
    fig.text(0.5, 0.025,
        "青色四边形=真值四角 | 绿色四边形=预测四角 | 红色文字=状态/拒绝原因",
        ha="center", fontsize=9, color="#333333")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.90, bottom=0.06, wspace=0.03, hspace=0.08)
    tmp = OUT_TMP / (factor + "_compare.png")
    fig.savefig(tmp, facecolor="white")
    plt.close(fig)
    return tmp

def main():
    t1 = build("angle", BASE / "角度组", [0, 15, 30, 45, 60],
               "实拍·角度组 — SIFT vs ORB 定位结果对比", lambda lv: f"角度{int(lv)}°")
    t2 = build("distance", BASE / "距离组", [0.5, 1.0, 1.5, 2.0, 3.0],
               "实拍·距离组 — SIFT vs ORB 定位结果对比", lambda lv: f"距离{lv:g}米")
    dst1 = BASE / "角度组" / "SIFT与ORB对比.png"
    dst2 = BASE / "距离组" / "SIFT与ORB对比.png"
    shutil.copyfile(t1, dst1)
    shutil.copyfile(t2, dst2)
    print("OK1", dst1)
    print("OK2", dst2)

if __name__ == "__main__":
    main()
