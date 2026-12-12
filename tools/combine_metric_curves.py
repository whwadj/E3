# -*- coding: utf-8 -*-
"""汇总对比曲线：SIFT vs ORB 的 6 个指标（接受率、核心耗时、归一化角点误差、
真值通过率、内点率、归一化重投影误差）分别随 分辨率/亮度/模糊/遮挡/角度/距离
的变化，每个指标一张图、2x3 共 6 个子图。

数据源：outputs/run01/summary.csv（每行 = 一个 case × 一种方法，repeats 已聚合，
每点取该等级下各行的中位数；空值表示未检出/无真值，曲线断开）。

输出：image_result/06_对比曲线/汇总对比/01_接受率.png ... 06_归一化重投影误差.png
"""
import csv
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path("C:/Users/25681/Desktop/EXE/E3")
SUMMARY = ROOT / "outputs" / "run01" / "summary.csv"
OUT = ROOT / "image_result" / "06_对比曲线" / "汇总对比"

# 注册中文字体（与 combine_sift_orb.py 相同的做法）
for fp in ["C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/msyhbd.ttc",
           "C:/Windows/Fonts/simhei.ttf", "C:/Windows/Fonts/simsun.ttc"]:
    if Path(fp).exists():
        try:
            font_manager.fontManager.addfont(fp)
            plt.rcParams["font.family"] = font_manager.FontProperties(fname=fp).get_name()
            break
        except Exception:
            pass
plt.rcParams["axes.unicode_minus"] = False

# (source, factor, 中文标题, x轴处理, xlabel)
GROUPS = [
    ("synthetic", "resolution", "分辨率（合成）", lambda lv: lv,           "scale"),
    ("synthetic", "brightness", "亮度（合成）",   lambda lv: lv,           "brightness factor"),
    ("synthetic", "blur",       "模糊（合成）",   lambda lv: lv,           "Gaussian ksize"),
    ("synthetic", "occlusion",  "遮挡（合成）",   lambda lv: lv * 100,     "occluded (%)"),
    ("real",      "angle",      "角度（实拍）",   lambda lv: lv,           "viewing angle (deg)"),
    ("real",      "distance",   "距离（实拍）",   lambda lv: lv,           "distance (m)"),
]

# (csv列, 文件名, 图题, ylabel, 是否转为百分比)
METRICS = [
    ("accepted_rate", "01_接受率",         "SIFT 与 ORB 的接受率随各因素的变化",
     "接受率 (%)", True),
    ("core_ms",      "02_核心耗时",        "SIFT 与 ORB 的核心耗时随各因素的变化",
     "核心耗时中位数 (ms)", False),
    ("corner_norm",  "03_归一化角点误差",  "SIFT 与 ORB 的归一化角点误差随各因素的变化",
     "角点误差 / 场景对角线", False),
    ("gt_pass_rate", "04_真值通过率",      "SIFT 与 ORB 的真值通过率随各因素的变化",
     "真值通过率 (%)", True),
    ("inlier_ratio", "05_内点率",          "SIFT 与 ORB 的内点率随各因素的变化",
     "内点率 (%)", True),
    ("reproj_norm",  "06_归一化重投影误差", "SIFT 与 ORB 的归一化重投影误差随各因素的变化",
     "重投影误差（归一化）", False),
]

STYLES = {"SIFT": dict(color="#0050b3", marker="o", linewidth=1.8),
          "ORB":  dict(color="#b35000", marker="s", linestyle="--", linewidth=1.8)}


def fnum(v):
    v = (v or "").strip()
    if v == "":
        return None
    try:
        return float(v)
    except ValueError:
        return None


def load_rows():
    with SUMMARY.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def series(rows, source, factor, method, metric):
    """返回 (x列表, y列表，含nan) —— x 为原始等级，y 为中位数"""
    subset = [r for r in rows if r["source"] == source and r["factor"] == factor]
    levels = sorted({float(r["level"]) for r in subset})
    xs, ys = [], []
    for lv in levels:
        vals = [fnum(r[metric]) for r in subset
                if r["method"] == method and float(r["level"]) == lv
                and fnum(r[metric]) is not None]
        xs.append(lv)
        ys.append(float(np.median(vals)) if vals else np.nan)
    return xs, ys


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_rows()
    for col, fname, suptitle, ylabel, as_pct in METRICS:
        fig, axes = plt.subplots(2, 3, figsize=(16.5, 9), dpi=150)
        for ax, (source, factor, ctitle, xmap, xlabel) in zip(axes.ravel(), GROUPS):
            plotted = False
            for method in ("SIFT", "ORB"):
                xs, ys = series(rows, source, factor, method, col)
                if not xs or all(not np.isfinite(y) for y in ys):
                    continue
                xs2 = [xmap(x) for x in xs]
                ys2 = [y * 100 if as_pct else y for y in ys]
                ax.plot(xs2, ys2, label=method, markersize=5, **STYLES[method])
                plotted = True
            ax.set_title(ctitle, fontsize=12)
            ax.set_xlabel(xlabel, fontsize=10)
            ax.set_ylabel(ylabel, fontsize=10)
            ax.grid(alpha=.25)
            if plotted:
                ax.legend(fontsize=9)
            else:
                ax.text(0.5, 0.5, "无数据", ha="center", va="center",
                        transform=ax.transAxes, fontsize=11, color="#888888")
        fig.suptitle(suptitle, fontsize=15, fontweight="bold")
        fig.text(0.5, 0.945,
                 "每点为该等级重复 5 次的中位数 | 分辨率/亮度/模糊/遮挡为合成序列，角度/距离为实拍 | 曲线断开 = 该等级未检出或无真值",
                 ha="center", fontsize=9.5, color="#444444")
        fig.tight_layout(rect=(0, 0, 1, 0.93))
        p = OUT / f"{fname}.png"
        fig.savefig(p, facecolor="white")
        plt.close(fig)
        print("OK", p)
    print("done")


if __name__ == "__main__":
    main()
