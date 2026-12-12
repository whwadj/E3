"""把 image_result/ 里按 01..142 编号的图片，按实验报告结构归类到中文命名的文件夹。

保留原编号作为文件名前缀，便于对照 discription.txt 的逐张说明。
归类逻辑与 tools/collect_images.py 完全一致（顺序来自同一份数据）。
"""
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "image_result"

# 各变量等级的中文标签
BRIGHTNESS = {0: "亮度x0.3", 1: "亮度x0.5", 2: "亮度x0.7", 3: "亮度x1.0", 4: "亮度x1.3", 5: "亮度x1.5"}
RESOLUTION = {0: "分辨率0.125", 1: "分辨率0.25", 2: "分辨率0.5", 3: "分辨率0.75", 4: "分辨率1.0"}
BLUR = {0: "模糊核1", 1: "模糊核3", 2: "模糊核5", 3: "模糊核9", 4: "模糊核15", 5: "模糊核21"}
OCCLUSION = {0: "遮挡0%", 1: "遮挡10%", 2: "遮挡20%", 3: "遮挡30%", 4: "遮挡40%", 5: "遮挡50%", 6: "遮挡60%"}
ANGLE = {0: "角度0度", 15: "角度15度", 30: "角度30度", 45: "角度45度", 60: "角度60度"}
DISTANCE = {0.5: "距离0.5米", 1.0: "距离1米", 1.5: "距离1.5米", 2.0: "距离2米", 3.0: "距离3米"}

METRIC_CN = {"accepted_rate": "接受率", "core_ms": "核心耗时", "corner_norm": "归一化角点误差",
             "gt_pass_rate": "真值通过率", "inlier_ratio": "内点率", "reproj_norm": "归一化重投影误差"}
PROC_CN = {"01_object_keypoints": "模板特征点", "02_scene_keypoints": "场景特征点",
           "03_good_matches": "有效匹配", "04_inlier_matches": "RANSAC内点"}

# number -> (目标文件夹相对路径, 新文件名)
plan = {}

def put(n, folder, name):
    plan[n] = (folder, f"{n:02d}_{name}.png")

# 1) 01-05 数据与真值
for n, name in [(1, "参考图画框四角"), (2, "参考模板"), (3, "实拍数据集总览"),
                (4, "真值标注_角度组"), (5, "真值标注_距离组")]:
    put(n, "01_数据与真值", name)

# 2) 06-09 合成控制变量序列
for n, name in [(6, "合成序列_亮度"), (7, "合成序列_分辨率"),
                (8, "合成序列_模糊"), (9, "合成序列_遮挡")]:
    put(n, "02_合成数据与控制变量", name)

# 3) 10-25 匹配流程分解
process_cases = [("angle_00_r01", "角度0度"), ("target01_blur_04", "模糊核15")]
n = 10
for case_id, label in process_cases:
    for method in ("SIFT", "ORB"):
        for proc in ("01_object_keypoints", "02_scene_keypoints", "03_good_matches", "04_inlier_matches"):
            put(n, "03_算法流程分解", f"{label}_{method}_{PROC_CN[proc]}")
            n += 1

# 4) 26-99 定位结果
det_cases = []
for v, lab in ANGLE.items():
    det_cases.append((f"angle_{v:02d}_r01", lab, "04_实拍实验_定位结果/角度组"))
for v, lab in DISTANCE.items():
    det_cases.append((f"distance_{int(round(v*100)):03d}_r01", lab, "04_实拍实验_定位结果/距离组"))
det_cases.append(("negative_r01", "负样本", "04_实拍实验_定位结果/负样本"))
for i, lab in BRIGHTNESS.items():
    det_cases.append((f"target01_brightness_{i:02d}", lab, "05_合成实验_定位结果/亮度组"))
for i, lab in RESOLUTION.items():
    det_cases.append((f"target01_resolution_{i:02d}", lab, "05_合成实验_定位结果/分辨率组"))
for i, lab in BLUR.items():
    det_cases.append((f"target01_blur_{i:02d}", lab, "05_合成实验_定位结果/模糊组"))
for i, lab in OCCLUSION.items():
    det_cases.append((f"target01_occlusion_{i:02d}", lab, "05_合成实验_定位结果/遮挡组"))
det_cases.append(("target01_blank", "负样本纯灰", "05_合成实验_定位结果/负样本"))
det_cases.append(("target01_noise", "负样本噪声", "05_合成实验_定位结果/负样本"))
for i, (case_id, lab, folder) in enumerate(det_cases):
    for j, method in enumerate(("SIFT", "ORB")):
        put(26 + i * 2 + j, folder, f"{lab}_{method}_定位")

# 5) 100-135 对比曲线
curve_groups = [
    ("real_target01_angle", "06_对比曲线/实拍角度"),
    ("real_target01_distance", "06_对比曲线/实拍距离"),
    ("synthetic_target01_blur", "06_对比曲线/合成模糊"),
    ("synthetic_target01_brightness", "06_对比曲线/合成亮度"),
    ("synthetic_target01_occlusion", "06_对比曲线/合成遮挡"),
    ("synthetic_target01_resolution", "06_对比曲线/合成分辨率"),
]
curve_metrics = ["accepted_rate", "core_ms", "corner_norm", "gt_pass_rate", "inlier_ratio", "reproj_norm"]
n = 100
for prefix, folder in curve_groups:
    for metric in curve_metrics:
        put(n, folder, f"{METRIC_CN[metric]}")
        n += 1

# 6) 136-142 汇总
for n, name in [(136, "核心耗时汇总"), (137, "内点率汇总"), (138, "接受率汇总"),
                (139, "真值通过率汇总"), (140, "负样本正确拒绝率"),
                (141, "失败案例汇总"), (142, "成功案例对照")]:
    put(n, "07_汇总对比_失败与成功案例", name)

# ---- 执行移动 ----
missing = []
for n in range(1, 143):
    src = SRC / f"{n:02d}.png"
    if not src.exists():
        missing.append(n)
        continue
    folder, name = plan[n]
    dst_dir = SRC / folder
    dst_dir.mkdir(parents=True, exist_ok=True)
    shutil.move(str(src), str(dst_dir / name))

print("missing:", missing)
print("moved:", 142 - len(missing))

# ---- 生成分类说明 ----
def tree_lines():
    lines = ["实验3 图片分类说明（按实验报告结构组织）",
             "=" * 60,
             "原始编号 01-142 保留为文件名前缀，逐张详细说明见 discription.txt。",
             ""]
    def walk(d, prefix):
        entries = sorted([p for p in d.iterdir()], key=lambda p: (p.is_file(), p.name))
        for e in entries:
            if e.is_dir():
                lines.append(f"{prefix}{e.name}/")
                walk(e, prefix + "    ")
            elif e.name.endswith(".png"):
                lines.append(f"{prefix}{e.name}")
    for d in sorted([p for p in SRC.iterdir() if p.is_dir()], key=lambda p: p.name):
        walk(d, "")
        lines.append("")
    return lines

with (SRC / "分类说明.txt").open("w", encoding="utf-8") as f:
    f.write("\n".join(tree_lines()) + "\n")

print("wrote 分类说明.txt")
