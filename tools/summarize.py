"""从 summary.csv 生成 markdown 汇总表（写入 outputs/run01/summary_tables.md）。"""
import csv
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "outputs" / "run01"
GROUPS = [("real", "angle", "实拍·角度", "0/15/30/45/60°"),
          ("real", "distance", "实拍·距离", "0.5/1.0/1.5/2.0/3.0 m"),
          ("synthetic", "brightness", "合成·亮度", "0.3~1.5"),
          ("synthetic", "resolution", "合成·分辨率", "0.125~1.0"),
          ("synthetic", "blur", "合成·模糊", "核 1~21"),
          ("synthetic", "occlusion", "合成·遮挡", "0~60%")]


def f(v, nd=2):
    if v in ("", None):
        return "—"
    try:
        return f"{float(v):.{nd}f}"
    except ValueError:
        return str(v)


def p(v):
    return "—" if v in ("", None) else f"{float(v)*100:.0f}%"


def main():
    rows = list(csv.DictReader((RUN / "summary.csv").open(encoding="utf-8-sig", newline="")))
    out = ["# 结果汇总表（由 outputs/run01/summary.csv 自动生成）", ""]
    out.append("说明：每格为 5 次重复的中位数；— 表示该项无有效值（例如未给出预测时不计算角点误差），"
               "不是 0。内点率 = 内点数 / ratio-test 后有效匹配数。")
    out.append("")
    for source, factor, cn, lv in GROUPS:
        sub = [r for r in rows if r["source"] == source and r["factor"] == factor]
        if not sub:
            continue
        out.append(f"## {cn}（{lv}）")
        out.append("")
        out.append("| level | 算法 | 模板/场景特征 | 有效匹配 | 内点 | 内点率 | 核心耗时 ms | 重投影 px | 角点误差 px | 角点误差/对角线 | IoU | 接受率 | GT 通过率 |")
        out.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for level in sorted({float(r["level"]) for r in sub}):
            for method in ("SIFT", "ORB"):
                r = next(x for x in sub if x["method"] == method and float(x["level"]) == level)
                out.append(
                    f"| {r['level']} | {method} | {r['object_keypoints']}/{r['scene_keypoints']} | "
                    f"{r['good_matches']} | {r['inliers']} | {p(r['inlier_ratio'])} | {f(r['core_ms'],0)} | "
                    f"{f(r['reproj_px'])} | {f(r['corner_px'])} | {f(r['corner_norm'],5)} | "
                    f"{f(r['iou'],3)} | {p(r['accepted_rate'])} | {p(r['gt_pass_rate'])} |")
        out.append("")

    out.append("## 分组汇总")
    out.append("")
    out.append("| 分组 | 算法 | 核心耗时中位数 ms | 内点率中位数 | 接受率 | GT 通过率 | 有效角点误差样本 |")
    out.append("|---|---|---|---|---|---|---|")
    for source, factor, cn, lv in GROUPS:
        sub = [r for r in rows if r["source"] == source and r["factor"] == factor]
        for method in ("SIFT", "ORB"):
            ms = [float(r["core_ms"]) for r in sub if r["method"] == method and r["core_ms"]]
            ir = [float(r["inlier_ratio"]) for r in sub if r["method"] == method and r["inlier_ratio"]]
            ac = [float(r["accepted_rate"]) for r in sub if r["method"] == method and r["accepted_rate"] != ""]
            gp = [float(r["gt_pass_rate"]) for r in sub if r["method"] == method and r["gt_pass_rate"] != ""]
            nerr = sum(1 for r in sub if r["method"] == method and r["corner_px"] != "")
            out.append(f"| {cn} | {method} | {f(np.median(ms),0)} | {p(np.median(ir))} | "
                       f"{p(np.mean(ac))} | {p(np.mean(gp)) if gp else '—'} | {nerr}/{len(sub)//2} |")
    out.append("")

    neg = [r for r in rows if r["factor"] == "negative"]
    out.append("## 负样本（未检出 = 正确拒绝）")
    out.append("")
    out.append("| case | 算法 | 状态 | 拒绝原因 | 有效匹配 | 内点 | 正确拒绝率 |")
    out.append("|---|---|---|---|---|---|---|")
    for r in neg:
        out.append(f"| {r['case_id']} | {r['method']} | {r['status']} | {r['reason'] or '—'} | "
                   f"{r['good_matches']} | {r['inliers']} | {p(r['negative_correct_rate'])} |")
    out.append("")

    fails = [r for r in rows if r["expected_present"] == "1" and r["status"] != "detected"]
    out.append("## 正样本失败清单")
    out.append("")
    if fails:
        out.append("| case | 算法 | 拒绝原因 | 有效匹配 | 内点 | 内点率 |")
        out.append("|---|---|---|---|---|---|")
        for r in fails:
            out.append(f"| {r['case_id']} | {r['method']} | {r['reason']} | {r['good_matches']} | "
                       f"{r['inliers']} | {p(r['inlier_ratio'])} |")
    else:
        out.append("无（所有正样本均被接受）")
    text = "\n".join(out) + "\n"
    (RUN / "summary_tables.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
