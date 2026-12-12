"""按 summary.csv 里保存的预测四角重绘 05_detection.png（不重新做特征匹配）。

用途：只调整“真值/预测”两条线的粗细与叠放顺序，使两者在重合时仍然都能看见。
所有几何数据都来自 outputs/run01/summary.csv 的实测结果，不重新计算、不修改数值。
"""
import csv
import json
import math
from pathlib import Path

import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment import load_image, save_image, read_manifest  # noqa: E402
RUN = ROOT / "outputs" / "run01"
VIS_MAX = 1700
FIELDS = ["case_id", "source", "target_id", "factor", "level",
          "reference", "scene", "gt_corners", "expected_present"]


def draw(dest, scene, r, gt):
    long_side = max(scene.shape[:2])
    f = 1.0 if long_side <= VIS_MAX else VIS_MAX / long_side
    img = scene if f == 1.0 else cv2.resize(scene, None, fx=f, fy=f,
                                            interpolation=cv2.INTER_AREA)
    if gt is not None:
        g = np.asarray(gt, np.float32) * f
        cv2.polylines(img, [np.rint(g).astype(np.int32)], True, (255, 180, 0), 6, cv2.LINE_AA)
    if r["predicted_corners"]:
        p = np.asarray(json.loads(r["predicted_corners"]), np.float32) * f
        cv2.polylines(img, [np.rint(p).astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
    label = f'{r["method"]}: {r["reason"] or r["status"]}'
    cv2.putText(img, label, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 1, cv2.LINE_AA)
    save_image(dest, img)


def main():
    cases = {}
    for man in ["data/real/manifest.csv", "data/synthetic/target01/manifest.csv"]:
        for row in read_manifest(ROOT / man):
            cases[row["case_id"]] = row
    with (RUN / "summary.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    n = 0
    for r in rows:
        case = cases[r["case_id"]]
        try:
            scene = load_image(case["scene"] if Path(case["scene"]).is_absolute()
                               else ROOT / case["scene"])
        except (OSError, ValueError):
            continue
        gt = json.loads(case["gt_corners"]) if case["gt_corners"] else None
        dest = RUN / "cases" / r["case_id"] / r["method"] / "05_detection.png"
        draw(dest, scene, r, gt)
        n += 1
    print("redrawn", n)


if __name__ == "__main__":
    main()
