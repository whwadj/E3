from pathlib import Path
SRC = Path(__file__).resolve().parents[1] / "image_result"
lines = ["实验3 图片分类说明（按实验报告结构组织）",
         "=" * 60,
         "原始编号 01-142 保留为文件名前缀，逐张详细说明见 discription.txt。",
         ""]
for d in sorted([p for p in SRC.iterdir() if p.is_dir()], key=lambda p: p.name):
    lines.append("")
    lines.append("## " + d.name + "/")
    def walk(dd, pre):
        for e in sorted(dd.iterdir(), key=lambda p: (p.is_file(), p.name)):
            if e.is_dir():
                lines.append(pre + e.name + "/")
                walk(e, pre + "    ")
            elif e.name.endswith(".png"):
                lines.append(pre + e.name)
    walk(d, "    ")
(SRC / "分类说明.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
n = len([p for p in SRC.rglob("*.png")])
print("png count:", n)
