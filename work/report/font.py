"""Extract an installed Noto Sans CJK SC Regular face for local rendering only."""
import hashlib
import os
from pathlib import Path
from fontTools.ttLib import TTCollection
from io import BytesIO

source = Path(os.environ.get("PHOPT_NOTO_TTC", "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"))
destination = Path(__file__).resolve().with_name("sc.otf")
if not source.is_file():
    raise SystemExit("请安装 Noto Sans CJK Regular 或设置 PHOPT_NOTO_TTC 指向常规体 TTC")
collection = TTCollection(source, recalcTimestamp=False)
face = next((f for f in collection.fonts if f["name"].getDebugName(1) == "Noto Sans CJK SC"
             and f["name"].getDebugName(2) == "Regular"), None)
if face is None:
    raise SystemExit("未在字体集合找到 Noto Sans CJK SC Regular")
data = BytesIO()
face.save(data)
with destination.open("xb") as output:
    output.write(data.getvalue())
print(face["name"].getDebugName(5), hashlib.sha256(data.getvalue()).hexdigest(), destination.name)
