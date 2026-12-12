import re
from pathlib import Path
SRC = Path(__file__).resolve().parents[1] / "image_result"
pat = re.compile(r"模糊核(\d+)")
renamed = []
for p in SRC.rglob("*.png"):
    if "模糊核" in p.name:
        new = pat.sub(lambda m: f"高斯模糊{m.group(1)}×{m.group(1)}", p.name)
        dst = p.with_name(new)
        p.rename(dst)
        renamed.append((p.parent.name, new))
print("renamed", len(renamed))
for folder, name in sorted(renamed):
    print(folder, "->", name)
