# -*- coding: utf-8 -*-
"""将 05_合成实验_定位结果 各分组文件夹中的定位图，
按 SIFT / ORB 分别合成一张"1 行 N 列"的总览图，
样式与 02_合成数据与控制变量 下的合成序列图（make_figures.fig_synthetic）一致：
matplotlib subplots(1, n, figsize=(2.6*n, 2.6), dpi=140)，
每张小图上方为等级标签，顶部居中标题，白底。

输出保存到各自分组文件夹内：SIFT_定位合成.png / ORB_定位合成.png
"""
from pathlib import Path

import cv2
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path("C:/Users/25681/Desktop/EXE/E3")
BASE = ROOT / "image_result" / "05_合成实验_定位结果"

# (folder, factor, levels) 与 make_figures.FACTORS / 文件名编号保持一致
GROUPS = [
    ("分辨率组", "resolution", [0.125, 0.25, 0.5, 0.75, 1.0]),
    ("亮度组",   "brightness",  [0.3, 0.5, 0.7, 1.0, 1.3, 1.5]),
    ("模糊组",   "blur",        [1, 3, 5, 9, 15, 21]),
    ("遮挡组",   "occlusion",   [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]),
]


def imread(p):
    return cv2.imdecode(np.fromfile(str(p), dtype=np.uint8), cv2.IMREAD_COLOR)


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


def parse_level(factor, tag):
    """从文件名第二段解析等级，如 分辨率0.125 / 亮度x0.3 / 高斯模糊1×1 / 遮挡10%"""
    if factor == "resolution":
        return float(tag.replace("分辨率", ""))
    if factor == "brightness":
        return float(tag.replace("亮度", "").replace("x", "").replace("X", ""))
    if factor == "blur":
        s = tag.replace("高斯模糊", "")
        return float(s.split("×")[0].split("x")[0].split("X")[0])
    if factor == "occlusion":
        return float(tag.replace("遮挡", "").replace("%", "")) / 100.0
    raise ValueError(factor)


def scan_folder(folder, factor):
    out = {}
    for f in sorted(folder.glob("*.png")):
        parts = f.stem.split("_")
        if len(parts) >= 3 and parts[2] in ("SIFT", "ORB"):
            lv = parse_level(factor, parts[1])
            out[(lv, parts[2])] = f
    return out


def build(folder, factor, levels, method, files):
    n = len(levels)
    fig, axes = plt.subplots(1, n, figsize=(2.6 * n, 2.6), dpi=140)
    axes = np.atleast_1d(axes)
    for ax, lv in zip(axes, levels):
        fp = files.get((float(lv), method))
        if fp is None:
            ax.axis("off")
            continue
        img = imread(fp)
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
        ax.set_title(labels_for(factor, lv), fontsize=9)
        ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{method} localization on synthetic {factor} series "
                 f"(same warp, one factor changed at a time)", fontsize=10)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    dst = folder / f"{method}_定位合成.png"
    fig.savefig(dst, facecolor="white")
    plt.close(fig)
    return dst


def main():
    for name, factor, levels in GROUPS:
        folder = BASE / name
        files = scan_folder(folder, factor)
        found = len(files)
        for method in ("SIFT", "ORB"):
            dst = build(folder, factor, levels, method, files)
            print("OK", dst)
        print(f"  [{name}] 匹配到 {found} 张定位图，等级 {levels}")
    print("done")


if __name__ == "__main__":
    main()
