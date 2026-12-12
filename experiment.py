import argparse
import csv
import json
import math
import platform
import time
from pathlib import Path

import cv2
import numpy as np

SEED = 42
FEATURES = 2000
RATIO = 0.75
MIN_MATCHES = 10
MIN_INLIERS = 8
MIN_INLIER_RATIO = 0.4
COVERAGE = 0.02
RANSAC_PX = 3.0  # threshold at scene diagonal 1000 pixels
METHODS = ("SIFT", "ORB")
FACTORS = {"brightness": [0.3, 0.5, 0.7, 1.0, 1.3, 1.5],
           "resolution": [0.125, 0.25, 0.5, 0.75, 1.0],
           "blur": [1, 3, 5, 9, 15, 21],
           "occlusion": [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]}
FIELDS = ["case_id", "source", "target_id", "factor", "level",
          "reference", "scene", "gt_corners", "expected_present"]
# Visualisation is drawn on a downscaled copy (metrics stay full resolution) so
# that 12 MP field photographs do not produce 100 MB drawings.
VIS_MAX = 1700
cv2.setNumThreads(1)
cv2.setRNGSeed(SEED)


def load_image(path):
    # imdecode avoids common non-ASCII path issues on Windows.
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(str(p))
    image = cv2.imdecode(np.fromfile(p, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or min(image.shape[:2]) < 2:
        raise ValueError(f"Invalid image: {p}")
    return image


def save_image(path, image):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError(str(p))
    data.tofile(p)


def corners(image):
    h, w = image.shape[:2]
    return np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def write_csv(path, rows, fields=None):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def read_manifest(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not set(FIELDS).issubset(reader.fieldnames or []):
            raise ValueError(f"Required CSV columns: {FIELDS}")
        rows = list(reader)
    seen = set()
    for row in rows:
        cid = row["case_id"]
        if not cid or cid in seen or not all(c.isascii() and
                (c.isalnum() or c in "_-") for c in cid):
            raise ValueError(f"Invalid/duplicate case_id: {cid}")
        seen.add(cid)
        for key in ("target_id", "factor"):
            value = row[key]
            if not value or not all(c.isascii() and (c.isalnum() or c in "_-") for c in value):
                raise ValueError(f"Invalid {key}: {value}")
        if row["source"] not in ("real", "synthetic", "official"):
            raise ValueError("Invalid source")
        if row["expected_present"] not in ("0", "1"):
            raise ValueError("expected_present must be 0 or 1")
        if not math.isfinite(float(row["level"])):
            raise ValueError("Invalid level")
        if row["gt_corners"]:
            gt = np.asarray(json.loads(row["gt_corners"]), dtype=np.float32)
            if (gt.shape != (4, 2) or not np.isfinite(gt).all()
                    or not cv2.isContourConvex(gt)
                    or cv2.contourArea(gt, oriented=True) <= 0):
                raise ValueError(f"Invalid ordered GT corners: {cid}")
            if row["expected_present"] == "0":
                raise ValueError("Negative sample cannot have target corners")
    return rows


def detector(method):
    if method == "SIFT":
        return cv2.SIFT_create(nfeatures=FEATURES), cv2.BFMatcher(cv2.NORM_L2)
    if method == "ORB":
        return cv2.ORB_create(nfeatures=FEATURES, WTA_K=2), cv2.BFMatcher(cv2.NORM_HAMMING)
    raise ValueError(method)


def match_pair(obj, scene, method):
    """No disk I/O or drawing in timed sections; returns metrics and drawing data."""
    cv2.setRNGSeed(SEED)
    det, matcher = detector(method)
    t0 = time.perf_counter()
    a = cv2.cvtColor(obj, cv2.COLOR_BGR2GRAY)
    b = cv2.cvtColor(scene, cv2.COLOR_BGR2GRAY)
    ka, da = det.detectAndCompute(a, None)
    kb, db = det.detectAndCompute(b, None)
    t1 = time.perf_counter()
    good = []
    if da is not None and db is not None and len(db) >= 2:
        pairs = matcher.knnMatch(da, db, k=2)
        # Deduplicate scene indices to reduce repeated geometric correspondences.
        candidates = sorted((p[0] for p in pairs if len(p) == 2
                            and p[0].distance < RATIO*p[1].distance),
                            key=lambda m: m.distance)
        used = set()
        for m in candidates:
            if m.trainIdx not in used:
                good.append(m)
                used.add(m.trainIdx)
    t2 = time.perf_counter()
    H, mask, src, dst = None, None, None, None
    diagonal = math.hypot(*b.shape)
    threshold = RANSAC_PX * diagonal / 1000
    if len(good) >= MIN_MATCHES:
        src = np.float32([ka[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
        dst = np.float32([kb[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
        try:
            H, mask = cv2.findHomography(src, dst, cv2.RANSAC, threshold,
                                        maxIters=2000, confidence=0.995)
        except cv2.error:
            H, mask = None, None
    t3 = time.perf_counter()
    r = dict(status="not_detected", reason="", object_keypoints=len(ka),
             scene_keypoints=len(kb), good_matches=len(good), inliers=0,
             inlier_ratio=None, reproj_px=None, reproj_norm=None,
             corner_px=None, corner_norm=None, iou=None, gt_pass=None,
             coverage=None, ransac_threshold_px=threshold,
             feature_ms=(t1-t0)*1000, match_ms=(t2-t1)*1000,
             ransac_ms=(t3-t2)*1000, core_ms=None, homography=None,
             predicted_corners=None)
    info = dict(ka=ka, kb=kb, good=good, mask=None, polygon=None)

    def finish(reason, accepted=False):
        r["reason"] = reason
        r["status"] = "detected" if accepted else "not_detected"
        r["core_ms"] = (time.perf_counter()-t0)*1000
        return r, info

    if da is None or db is None or len(db) < 2:
        return finish("insufficient_descriptors")
    if len(good) < MIN_MATCHES:
        return finish("insufficient_matches")
    if H is None or mask is None or not np.isfinite(H).all() or np.linalg.matrix_rank(H) < 3:
        return finish("invalid_homography")
    valid = mask.ravel().astype(bool)
    n = int(valid.sum())
    info["mask"] = valid.astype(int).tolist()
    r.update(inliers=n, inlier_ratio=n/len(good), homography=H.tolist())
    if n:
        err = np.linalg.norm((cv2.perspectiveTransform(src[valid], H)-dst[valid]).reshape(-1,2), axis=1)
        if np.isfinite(err).all():
            r.update(reproj_px=float(err.mean()), reproj_norm=float(err.mean()/diagonal))
    if n < MIN_INLIERS:
        return finish("insufficient_inliers")
    if r["inlier_ratio"] < MIN_INLIER_RATIO:
        return finish("low_inlier_ratio")
    if r["reproj_px"] is None:
        return finish("invalid_reprojection")
    h, w = a.shape
    coverage = cv2.contourArea(cv2.convexHull(src[valid]))/(h*w)
    r["coverage"] = float(coverage)
    if coverage < COVERAGE:
        return finish("poor_spatial_coverage")
    c = corners(obj)
    den = np.column_stack([c, np.ones(4)]) @ H[2]
    scale = np.max(np.abs(den))
    if scale == 0 or np.any(np.abs(den) < 1e-8*scale) or not (
            np.all(den > 0) or np.all(den < 0)):
        return finish("projective_singularity")
    p = cv2.perspectiveTransform(c.reshape(-1,1,2), H).reshape(-1,2)
    if not np.isfinite(p).all() or np.max(np.abs(p)) > 100*diagonal:
        return finish("invalid_corners")
    area = cv2.contourArea(p)
    if not cv2.isContourConvex(p) or cv2.contourArea(p, oriented=True) <= 0:
        return finish("invalid_polygon")
    if area < max(16, 0.0005*b.size) or area > 2*b.size:
        return finish("invalid_area")
    intersection, _ = cv2.intersectConvexConvex(p, corners(scene))
    if intersection/area < 0.25:
        return finish("outside_scene")
    info["polygon"] = p
    r["predicted_corners"] = p.tolist()
    return finish("accepted", True)


def evaluate_ground_truth(r, gt, scene):
    """Independent of RANSAC fit; do not fabricate error when no prediction."""
    if gt is None or r["predicted_corners"] is None:
        if gt is not None:
            r["gt_pass"] = False
        return
    p = np.float32(r["predicted_corners"])
    gt = np.float32(gt)
    diagonal = math.hypot(*scene.shape[:2])
    e = float(np.linalg.norm(p-gt, axis=1).mean())
    intersection, _ = cv2.intersectConvexConvex(p, gt)
    union = cv2.contourArea(p)+cv2.contourArea(gt)-intersection
    iou = float(np.clip(intersection/union, 0, 1)) if union > 0 else None
    r.update(corner_px=e, corner_norm=e/diagonal, iou=iou,
             gt_pass=bool(e/diagonal <= 0.01 and iou is not None and iou >= 0.90))


def _scale_kps(kps, f):
    if not kps or f == 1.0:
        return kps
    return [cv2.KeyPoint(k.pt[0]*f, k.pt[1]*f, k.size*f, k.angle,
                         k.response, k.octave, k.class_id) for k in kps]


def visualize(out, obj, scene, r, info, gt=None):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("01_object_keypoints.png", "02_scene_keypoints.png",
                 "03_good_matches.png", "04_inlier_matches.png", "05_detection.png"):
        (out/name).unlink(missing_ok=True)
    # Drawing happens on a downscaled copy; every metric above is full resolution.
    long_side = max(scene.shape[:2])
    f = 1.0 if long_side <= VIS_MAX else VIS_MAX/long_side
    obj_d = obj if f == 1.0 else cv2.resize(obj, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    scene_d = scene if f == 1.0 else cv2.resize(scene, None, fx=f, fy=f, interpolation=cv2.INTER_AREA)
    ka, kb = _scale_kps(info["ka"], f), _scale_kps(info["kb"], f)
    polygon = info["polygon"]
    gt_d = gt
    if f != 1.0:
        polygon = None if polygon is None else np.float32(polygon)*f
        gt_d = None if gt is None else np.float32(gt)*f
    flags = cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS
    save_image(out/"01_object_keypoints.png", cv2.drawKeypoints(obj_d,ka,None,(0,255,0),flags))
    save_image(out/"02_scene_keypoints.png", cv2.drawKeypoints(scene_d,kb,None,(0,255,0),flags))
    flags = cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS
    save_image(out/"03_good_matches.png", cv2.drawMatches(
        obj_d,ka,scene_d,kb,info["good"],None,
        matchColor=(0,220,255),flags=flags))
    if info["mask"] is not None:
        save_image(out/"04_inlier_matches.png", cv2.drawMatches(
            obj_d,ka,scene_d,kb,info["good"],None,
            matchColor=(0,255,0),matchesMask=info["mask"],flags=flags))
    img = scene_d.copy()
    # GT drawn thick and first so overlapping predictions stay visible on top of it.
    if gt_d is not None:
        cv2.polylines(img,[np.rint(gt_d).astype(np.int32)],True,(255,180,0),6,cv2.LINE_AA)
    if polygon is not None:
        cv2.polylines(img,[np.rint(polygon).astype(np.int32)],True,(0,255,0),2,cv2.LINE_AA)
    cv2.putText(img,f'{r["method"]}: {r["reason"]}',(8,22),
                cv2.FONT_HERSHEY_SIMPLEX,0.5,(0,0,255),1,cv2.LINE_AA)
    save_image(out/"05_detection.png",img)


def generate(reference, out, target_id):
    """All four degradation families start from the same known planar warp."""
    obj = load_image(reference)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    w, h = 960, 720
    gt = np.float32([[180,130],[730,95],[790,610],[145,570]])
    H = cv2.getPerspectiveTransform(corners(obj),gt)
    base = cv2.warpPerspective(obj,H,(w,h),borderValue=(160,160,160))
    rows = []
    for factor, levels in FACTORS.items():
        for i, level in enumerate(levels):
            img, g = base.copy(), gt.copy()
            if factor == "brightness":
                img = np.clip(img.astype(np.float32)*level,0,255).astype(np.uint8)
            elif factor == "resolution":
                nw, nh = max(2,round(w*level)), max(2,round(h*level))
                img = cv2.resize(img,(nw,nh),interpolation=cv2.INTER_AREA)
                g = (g+0.5)*np.float32([nw/w,nh/h])-0.5
            elif factor == "blur":
                if level > 1:
                    img = cv2.GaussianBlur(img,(level,level),0)
            elif factor == "occlusion" and level > 0:
                # Mask in template coordinates; report fraction of original template area,
                # not the scene area or the perspective-projected pixel area.
                oh, ow = obj.shape[:2]
                mask = np.zeros((oh,ow),np.uint8)
                mask[:,:round(ow*level)] = 255
                mask = cv2.warpPerspective(mask,H,(w,h),flags=cv2.INTER_NEAREST)
                img[mask>0] = (110,110,110)
            cid = f"{target_id}_{factor}_{i:02d}"
            p = out/f"{cid}.png"
            save_image(p,img)
            rows.append(dict(case_id=cid,source="synthetic",target_id=target_id,
                             factor=factor,level=level,reference=str(Path(reference).resolve()),
                             scene=str(p.resolve()),gt_corners=json.dumps(g.tolist()),
                             expected_present=1))
    # Negative controls are explicitly synthetic, not real scenes.
    for name,img in [("blank",np.zeros_like(base)),
                     ("noise",np.random.default_rng(SEED).integers(0,256,base.shape,dtype=np.uint8))]:
        cid = f"{target_id}_{name}"
        p = out/f"{cid}.png"
        save_image(p,img)
        rows.append(dict(case_id=cid,source="synthetic",target_id=target_id,
                         factor="negative",level=0,reference=str(Path(reference).resolve()),
                         scene=str(p.resolve()),gt_corners="",expected_present=0))
    write_csv(out/"manifest.csv",rows,FIELDS)
    return rows


def run(manifests, output, repeats=5):
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    out = Path(output)
    out.mkdir(parents=True,exist_ok=True)
    if any(out.iterdir()):
        raise ValueError("Output directory must be empty; choose a new run directory")
    cases = [r for p in manifests for r in read_manifest(p)]
    if not cases or len({r["case_id"] for r in cases}) != len(cases):
        raise ValueError("Empty manifests or duplicate case_id across files")
    # One warmup per method; both algorithms share identical inputs and thread count.
    sample = np.random.default_rng(SEED).integers(0,256,(160,160,3),dtype=np.uint8)
    for method in METHODS:
        match_pair(sample,sample,method)
    all_rows, summary = [], []
    for case in cases:
        gt = json.loads(case["gt_corners"]) if case["gt_corners"] else None
        try:
            obj, scene = load_image(case["reference"]), load_image(case["scene"])
        except (OSError, ValueError, cv2.error) as exc:
            for method in METHODS:
                summary.append({**case,"method":method,"status":"error","reason":str(exc),
                                "repeats":0,"accepted_rate":None,"gt_pass_rate":None})
            continue
        results = {m: [] for m in METHODS}
        last = {}
        for i in range(repeats):
            order = METHODS if i%2 == 0 else METHODS[::-1]
            for method in order:
                try:
                    r, info = match_pair(obj,scene,method)
                    evaluate_ground_truth(r,gt,scene)
                except (cv2.error, ValueError, np.linalg.LinAlgError) as exc:
                    r = dict(status="error",reason=str(exc))
                    info = None
                row = {**case,**r,"method":method,"repeat":i+1}
                if case["expected_present"] == "0" and r["status"] != "error":
                    row["negative_correct"] = r["status"] == "not_detected"
                else:
                    row["negative_correct"] = None
                all_rows.append(row)
                results[method].append(row)
                last[method]=(row,info)
        for method in METHODS:
            records = results[method]
            representative, info = last[method]
            s = {**representative,"repeats":repeats}
            s.pop("repeat",None)
            s["negative_correct_rate"] = (sum(x.get("negative_correct") is True for x in records)/repeats
                                          if case["expected_present"] == "0" else None)
            s["accepted_rate"] = sum(x["status"]=="detected" for x in records)/repeats
            # A failed detection with GT counts as failure, not a zero error.
            s["gt_pass_rate"] = (sum(x.get("gt_pass") is True for x in records)/repeats
                                 if gt is not None else None)
            for metric in ("feature_ms","match_ms","ransac_ms","core_ms","inlier_ratio",
                           "reproj_px","reproj_norm","corner_px","corner_norm","iou"):
                vals = [x[metric] for x in records if x.get(metric) is not None]
                s[metric] = float(np.median(vals)) if vals else None
                s[metric+"_n"] = len(vals)
            summary.append(s)
            dest = out/"cases"/case["case_id"]/method
            if info is not None:
                visualize(dest,obj,scene,representative,info,gt)
            dest.mkdir(parents=True,exist_ok=True)
            (dest/"metrics.json").write_text(json.dumps(
                {"representative":representative,"summary":s},ensure_ascii=False,
                indent=2,allow_nan=False),encoding="utf-8")
        print(case["case_id"],[(m,last[m][0]["status"]) for m in METHODS],flush=True)
    def export(path, rows):
        fields = list(dict.fromkeys(k for r in rows for k in r))
        if rows:
            write_csv(path,rows,fields)
    export(out/"runs.csv",all_rows)
    export(out/"summary.csv",summary)
    (out/"environment.json").write_text(json.dumps({
        "python":platform.python_version(),"opencv":cv2.__version__,
        "numpy":np.__version__,"platform":platform.platform(),"cpu":platform.processor(),
        "threads":cv2.getNumThreads(),"seed":SEED,"features":FEATURES,"ratio":RATIO,
        "min_matches":MIN_MATCHES,"min_inliers":MIN_INLIERS,
        "min_inlier_ratio":MIN_INLIER_RATIO,"coverage":COVERAGE,
        "ransac_px_per_1000_diagonal":RANSAC_PX,"repeats":repeats,
        "manifests":[str(p) for p in manifests]},indent=2),encoding="utf-8")
    return summary


def plot_results(summary_path, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    with Path(summary_path).open(encoding="utf-8-sig",newline="") as f:
        rows = list(csv.DictReader(f))
    out = Path(output)
    out.mkdir(parents=True,exist_ok=True)
    groups = sorted({(r["source"],r["target_id"],r["factor"]) for r in rows})
    for source,target,factor in groups:
        if factor == "negative":
            continue
        subset = [r for r in rows if (r["source"],r["target_id"],r["factor"]) ==
                  (source,target,factor)]
        for metric in ["inlier_ratio","core_ms","reproj_norm","corner_norm",
                       "accepted_rate","gt_pass_rate"]:
            fig, ax = plt.subplots(figsize=(7,4))
            plotted = False
            for method in METHODS:
                x, y = [], []
                for level in sorted({float(r["level"]) for r in subset}):
                    vals = [float(r[metric]) for r in subset
                            if r["method"]==method and float(r["level"])==level and r.get(metric)]
                    x.append(level)
                    y.append(float(np.median(vals)) if vals else np.nan)
                if np.isfinite(y).any():
                    ax.plot(x,y,marker="o",label=method)
                    plotted = True
            if plotted:
                ax.set(xlabel=factor,ylabel=metric,title=f"{source} / {target} / {factor}")
                ax.grid(alpha=.25)
                ax.legend()
                fig.tight_layout()
                fig.savefig(out/f"{source}_{target}_{factor}_{metric}.png",dpi=150)
            plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command",required=True)
    g = sub.add_parser("generate")
    g.add_argument("--reference",required=True)
    g.add_argument("--output",default="data/synthetic")
    g.add_argument("--target-id",default="target01")
    r = sub.add_parser("run")
    r.add_argument("--manifest",nargs="+",required=True)
    r.add_argument("--output",default="outputs/run01")
    r.add_argument("--repeats",type=int,default=5)
    v = sub.add_parser("plot")
    v.add_argument("--summary",required=True)
    v.add_argument("--output",required=True)
    a = p.parse_args()
    if a.command == "generate":
        if not a.target_id or not all(c.isascii() and (c.isalnum() or c in "_-") for c in a.target_id):
            p.error("target-id must be ASCII letters, digits, underscore or hyphen")
        generate(a.reference,a.output,a.target_id)
    elif a.command == "run":
        run(a.manifest,a.output,a.repeats)
    else:
        plot_results(a.summary,a.output)

if __name__ == "__main__":
    main()
