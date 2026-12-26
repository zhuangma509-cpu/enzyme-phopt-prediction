"""Offline source check. Uses only Python's standard library, never imports the experiment."""
import ast
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

root = Path(__file__).resolve().parent
if not __debug__:
    raise SystemExit("请启用 Python 断言")
listed = set()
for record in (root / "SHA256SUMS").read_text().splitlines():
    digest, name = record.split("  ", 1)
    path = root / name
    assert path.resolve().is_relative_to(root) and name not in listed, name
    assert hashlib.sha256(path.read_bytes()).hexdigest() == digest, name
    listed.add(name)

versions = dict(line.split("==") for line in (root/"work/env/requirements.txt").read_text().splitlines())
packages = {"sklearn":"scikit-learn", "Bio":"biopython", "PIL":"pillow", "esm":"fair-esm"}
for name in sorted(listed):
    path = root / name
    if name.endswith(".sh"):
        subprocess.run(["bash","-n",str(path)],check=True)
    if not name.endswith(".py"):
        continue
    text = path.read_text()
    compile(text, name, "exec")
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            modules = [n.name for n in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [node.module]
        else:
            continue
        for module in modules:
            m = module.split(".")[0]
            if m in sys.stdlib_module_names or packages.get(m,m.lower()) in versions:
                continue
            assert any(f"work/{d}/{m}.py" in listed for d in ("models","evaluation","preflight")), (name,m)
for f in ("README.md","work/esm/launch.sh","work/env/recreate.sh"):
    for cmd in re.findall(r'work/[\w/.-]+\.(?:sh|py|sha256|txt|html)\b',(root/f).read_text()):
        assert cmd in listed, cmd
rules = json.loads((root/"work/models/rules.json").read_text())
assert rules["source_sha256"] in (root/"work/evaluation/evaluate_once.py").read_text()
assert rules["source_sha256"] in (root/"README.md").read_text()
assert (root/"work/esm/weights.sha256").read_text().split()[0] in (root/"README.md").read_text()
print(f"通过 · {len(listed)} 项摘要、源码语法、命令路径与依赖声明。未验证运行环境、外部输入或实验结果。")
