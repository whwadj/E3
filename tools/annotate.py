"""半自动真值标注：检测装裱画框外沿四边形。

用途
----
1. 从正面参考照片中裁出整个平面目标（画框外沿四边形 -> 矩形），
   生成 data/reference/target01.png；
2. 在每张实拍场景照片中检测同一个画框的外沿四边形，作为人工可复核的
   真值角点（gt_corners），写入 data/real/manifest.csv；
3. 输出放大的标注叠加图，供人工逐张检查（不准把 SIFT/ORB 的预测当作真值）。

方法
----
灰度阈值取连通域 -> 取最大外轮廓 -> approxPolyDP 得到 4 点多边形 ->
用轮廓点做 Huber 直线拟合、四线求交得到亚像素角点。
再用"框边颜色"判据（暗红色木框）确认该四边形确实是画框外沿，
避免把画纸、墙面阴影或其它物体误当成目标。

局限
----
- 该标注是半自动的，不是人工逐点点击；四角误差约 1~5 px（4080 px 宽图像），
  远小于判据 1% 对角线（约 50 px）。
- 目标超出视场（0.5 m 距离）时画框不完整，工具会拒绝给出真值。
"""
import argparse
import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
FIELDS = ["case_id", "source", "target_id", "factor", "level",
          "reference", "scene", "gt_corners", "expected_present"]


def resize_max(image, longest):
    h, w = image.shape[:2]
    m = max(h, w)
    if m <= longest:
        return image, 1.0
    f = longest / m
    return cv2.resize(image, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), f


def order_quad(points):
    """左上、右上、右下、左下（图像坐标系，y 向下）。"""
    q = np.asarray(points, np.float32).reshape(4, 2)
    s = q.sum(1)
    d = np.diff(q, axis=1).ravel()  # y - x
    out = np.zeros((4, 2), np.float32)
    out[0] = q[np.argmin(s)]
    out[2] = q[np.argmax(s)]
    out[1] = q[np.argmin(d)]
    out[3] = q[np.argmax(d)]
    return out


def _fit_edge(contour_pts, p0, p1, band=4.0):
    pts = contour_pts.reshape(-1, 2).astype(np.float32)
    d = p1 - p0
    L = float(np.linalg.norm(d))
    if L < 5:
        return p0, p1
    d = d / L
    n = np.array([-d[1], d[0]], np.float32)
    rel = pts - p0
    t = rel @ d
    off = np.abs(rel @ n)
    sel = pts[(t > 0.05 * L) & (t < 0.95 * L) & (off < band)]
    if len(sel) < 12:
        sel = pts[(t > 0.05 * L) & (t < 0.95 * L) & (off < band + 10)]
    if len(sel) < 8:
        return p0, p1
    vx, vy, x0, y0 = cv2.fitLine(sel, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    for _ in range(2):
        nn = np.array([-vy, vx], np.float32)
        rel2 = pts - np.array([x0, y0], np.float32)
        off2 = np.abs(rel2 @ nn)
        sel2 = pts[off2 < 3.0]
        if len(sel2) < 8:
            break
        vx, vy, x0, y0 = cv2.fitLine(sel2, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    a = np.array([x0, y0], np.float32)
    b = a + np.array([vx, vy], np.float32)
    return a, b


def _intersect(l1, l2):
    (a1, a2), (b1, b2) = l1, l2
    A = np.array([[a2[0] - a1[0], -(b2[0] - b1[0])],
                  [a2[1] - a1[1], -(b2[1] - b1[1])]], np.float64)
    rhs = np.array([b1[0] - a1[0], b1[1] - a1[1]], np.float64)
    try:
        t = np.linalg.solve(A, rhs)
    except np.linalg.LinAlgError:
        return None
    return a1 + t[0] * (a2 - a1)


def refine_by_gradient(gray, quad, reach=22.0, step=0.5, min_grad=4.0):
    """用灰度梯度亚像素定位四条框边，再求交得到四角。

    与阈值轮廓法相比，该步骤与阈值无关：沿每条边的法线方向搜索强度下降最陡的位置
    （墙/画面 -> 深色木框），因而不会把画框外侧的阴影一并算进四边形。
    """
    q = np.asarray(quad, np.float32).reshape(4, 2)
    h, w = gray.shape[:2]
    centre = q.mean(0)
    offs = np.arange(-reach, reach + step / 2, step, dtype=np.float32)
    lines = []
    for i in range(4):
        p0, p1 = q[i], q[(i + 1) % 4]
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 30:
            return None
        d = d / L
        n = np.array([-d[1], d[0]], np.float32)
        if np.dot(centre - (p0 + p1) / 2, n) < 0:
            n = -n
        count = int(np.clip(L, 60, 700))
        ts = np.linspace(0.06, 0.94, count).astype(np.float32)
        base = p0[None, :] + ts[:, None] * (p1 - p0)[None, :]
        xs = base[None, :, 0] + offs[:, None] * n[0]
        ys = base[None, :, 1] + offs[:, None] * n[1]
        prof = cv2.remap(gray, xs.astype(np.float32), ys.astype(np.float32),
                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
        g = np.gradient(prof, axis=0) / step
        idx = np.argmin(g, axis=0)
        cols = np.arange(len(ts))
        best = g[idx, cols]
        ok = (best < -min_grad) & (idx > 0) & (idx < len(offs) - 1)
        if ok.sum() < max(8, 0.15 * count):
            return None
        i0 = idx[ok]
        c0 = cols[ok]
        g0, g1, g2 = g[i0 - 1, c0], g[i0, c0], g[i0 + 1, c0]
        denom = (g0 - 2 * g1 + g2)
        delta = np.where(np.abs(denom) > 1e-6, 0.5 * (g0 - g2) / denom, 0.0)
        o = offs[i0] + np.clip(delta, -1, 1) * step
        pts = base[c0] + o[:, None] * n[None, :]
        sel = np.ones(len(pts), bool)
        for _ in range(2):
            if sel.sum() < 10:
                break
            vx, vy, x0, y0 = cv2.fitLine(pts[sel].astype(np.float32), cv2.DIST_HUBER,
                                         0, 0.01, 0.01).ravel()
            res = np.abs((pts[:, 0] - x0) * (-vy) + (pts[:, 1] - y0) * vx)
            new = res < max(1.5, 3 * np.median(res[sel]))
            if new.sum() < 10:
                break
            sel = new
        vx, vy, x0, y0 = cv2.fitLine(pts[sel].astype(np.float32), cv2.DIST_HUBER,
                                     0, 0.01, 0.01).ravel()
        a = np.array([x0, y0], np.float32)
        lines.append((a, a + np.array([vx, vy], np.float32)))
    corners_ = [_intersect(lines[i], lines[(i + 1) % 4]) for i in range(4)]
    if any(c is None for c in corners_):
        return None
    out = order_quad(np.asarray(corners_, np.float32))
    if not cv2.isContourConvex(out) or cv2.contourArea(out, oriented=True) <= 0:
        return None
    return out


def frame_border_score(img, quad):
    """四边形内侧 3~8 px 带内的像素是否呈暗红木框色（0~1）。"""
    h, w = img.shape[:2]
    quad = np.asarray(quad, np.float32)
    centre = quad.mean(0)
    hits, total = 0, 0
    for i in range(4):
        p0, p1 = quad[i], quad[(i + 1) % 4]
        d = p1 - p0
        L = float(np.linalg.norm(d))
        if L < 20:
            return 0.0
        d = d / L
        n = np.array([-d[1], d[0]], np.float32)
        if np.dot(centre - (p0 + p1) / 2, n) < 0:
            n = -n
        for t in np.linspace(0.10, 0.90, int(max(12, L / 6))):
            base = p0 + t * (p1 - p0)
            for o in np.arange(3.0, 8.0, 0.5):
                pt = base + n * o
                x, y = int(round(pt[0])), int(round(pt[1]))
                if 0 <= x < w and 0 <= y < h:
                    b, g, r = (float(v) for v in img[y, x])
                    total += 1
                    if (b + g + r) / 3.0 < 150 and (r - g) > 5 and (r - b) > 10:
                        hits += 1
    return hits / total if total else 0.0


def detect_frame(image, longest=1600):
    """返回 (quad_full_res or None, score, work_image, scale)。"""
    work, sc = resize_max(image, longest)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    best = None
    candidates = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    # 只取较暗的阈值：画框外沿之外的投影/阴影灰度较高，阈值放大会把阴影并进来，
    # 使拟合出的四边形整体外扩几十像素。因此候选里取“颜色判据通过且面积最小”的那个。
    for thr in (80, 100, 120):
        mask = (gray < thr).astype(np.uint8) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)[:5]
        for c in contours:
            area = cv2.contourArea(c)
            if area < 0.002 * mask.size:
                continue
            peri = cv2.arcLength(c, True)
            ap = cv2.approxPolyDP(c, 0.02 * peri, True)
            if len(ap) != 4:
                continue
            q = order_quad(ap.reshape(-1, 2))
            if not cv2.isContourConvex(q) or cv2.contourArea(q, oriented=True) <= 0:
                continue
            score = frame_border_score(work, q)
            if score >= 0.85:
                candidates.append((cv2.contourArea(q), score, q, c))
            if best is None or score > best[0] + 1e-9:
                best = (score, q, c)
    if candidates:
        area, score, q, c = min(candidates, key=lambda t: t[0])
    elif best is not None and best[0] >= 0.45:
        score, q, c = best
    else:
        return None, (best[0] if best else 0.0), work, sc
    if score < 0.45:
        return None, score, work, sc
    # 阈值四边形只作为初值：回到原图尺度后用灰度梯度做亚像素边定位，再求交得四角。
    gray_full = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    refined = refine_by_gradient(gray_full, q / sc)
    if refined is None:
        lines = [_fit_edge(c, q[i], q[(i + 1) % 4]) for i in range(4)]
        r2 = [_intersect(lines[i], lines[(i + 1) % 4]) for i in range(4)]
        if any(p is None for p in r2):
            r2 = q
        refined = order_quad(np.asarray(r2, np.float32))
        if not cv2.isContourConvex(refined) or cv2.contourArea(refined, oriented=True) <= 0:
            refined = q
        refined = refined / sc
    return refined, frame_border_score(work, refined * sc), work, sc


def overlay(image, quad, label, longest=1400):
    work, sc = resize_max(image, longest)
    if quad is not None:
        q = np.asarray(quad, np.float32) * sc
        cv2.polylines(work, [np.rint(q).astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
        for i, pt in enumerate(q):
            p = tuple(np.rint(pt).astype(int))
            cv2.circle(work, p, 11, (255, 0, 255), 2, cv2.LINE_AA)
            cv2.putText(work, str(i), (p[0] + 12, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX,
                        0.7, (255, 0, 255), 2, cv2.LINE_AA)
    cv2.putText(work, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2, cv2.LINE_AA)
    return work


def write_csv(path, rows, fields=FIELDS):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def imread(path):
    p = Path(path)
    img = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"cannot read {p}")
    return img


def imwrite(path, img):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise OSError(str(p))
    buf.tofile(p)


CASES = [
    # case_id, factor, level, relative scene path
    ("angle_00_r01", "angle", 0.0, "angle/angle_00.jpg"),
    ("angle_15_r01", "angle", 15.0, "angle/angle_15.jpg"),
    ("angle_30_r01", "angle", 30.0, "angle/angle_30.jpg"),
    ("angle_45_r01", "angle", 45.0, "angle/angle_45.jpg"),
    ("angle_60_r01", "angle", 60.0, "angle/angle_60.jpg"),
    ("distance_050_r01", "distance", 0.5, "distance/distance_050.jpg"),
    ("distance_100_r01", "distance", 1.0, "distance/distance_100.jpg"),
    ("distance_150_r01", "distance", 1.5, "distance/distance_150.jpg"),
    ("distance_200_r01", "distance", 2.0, "distance/distance_200.jpg"),
    ("distance_300_r01", "distance", 3.0, "distance/distance_300.jpg"),
    ("negative_r01", "negative", 0.0, "negative/negative_01.jpg"),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report", action="store_true", help="打印各图检测诊断")
    args = ap.parse_args()

    ref_dir = DATA / "reference"
    ref_dir.mkdir(parents=True, exist_ok=True)
    out_dir = ROOT / "outputs" / "annotation"
    out_dir.mkdir(parents=True, exist_ok=True)

    ref_img = imread(DATA / "real" / "reference" / "reference.jpg")
    quad, score, _, _ = detect_frame(ref_img)
    if quad is None:
        raise SystemExit(f"参考图未检测到画框 (score={score:.2f})")
    e_top = np.linalg.norm(quad[1] - quad[0])
    e_bot = np.linalg.norm(quad[2] - quad[3])
    e_left = np.linalg.norm(quad[3] - quad[0])
    e_right = np.linalg.norm(quad[2] - quad[1])
    side_w = int(round((e_top + e_bot) / 2))
    side_h = int(round((e_left + e_right) / 2))
    print(f"reference quad={np.round(quad,1).tolist()} score={score:.2f} "
          f"size~{side_w}x{side_h}")
    S = 1400
    dst = np.float32([[0, 0], [S - 1, 0], [S - 1, S - 1], [0, S - 1]])
    H = cv2.getPerspectiveTransform(quad.astype(np.float32), dst)
    target = cv2.warpPerspective(ref_img, H, (S, S), flags=cv2.INTER_CUBIC)
    imwrite(ref_dir / "target01.png", target)
    imwrite(out_dir / "reference_gt.png", overlay(ref_img, quad, "reference.jpg frame quad"))

    rows = []
    for cid, factor, level, rel in CASES:
        scene_path = DATA / "real" / rel
        img = imread(scene_path)
        q, sc, _, _ = detect_frame(img)
        if cid.startswith("negative"):
            q = None
        if args.report:
            print(f"{cid}: score={sc:.3f} quad={'None' if q is None else np.round(q,1).tolist()}")
        if q is not None:
            imwrite(out_dir / f"{cid}_gt.png", overlay(img, q, f"{cid} GT corners"))
        else:
            imwrite(out_dir / f"{cid}_gt.png", overlay(img, None, f"{cid} no target / no GT"))
        rows.append(dict(
            case_id=cid, source="real", target_id="target01", factor=factor,
            level=level,
            reference="data/reference/target01.png",
            scene=f"data/real/{rel}",
            gt_corners="" if q is None else json.dumps(
                [[round(float(x), 1), round(float(y), 1)] for x, y in q]),
            expected_present=0 if cid.startswith("negative") else 1,
        ))
    write_csv(DATA / "real" / "manifest.csv", rows)
    print(f"wrote {DATA / 'real' / 'manifest.csv'}")


if __name__ == "__main__":
    main()
