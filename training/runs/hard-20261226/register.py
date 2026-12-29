"""Register a trained-on weight in a checkout of the product (branch push-hard): python register.py <checkout> <name> <adapter.safetensors> <knots.json> <rule.json: pick_hard's limits>
Starts from the committed files each time, so that it can be run again with another weight. The knots only put its readings on the shipped one's scale; 'less', what the
picked limits had taken off each reading, goes into the limits, so that a limit nobody registered means what it did (tried on the picking half: the same answers either way)."""
import hashlib, json, math, shutil, subprocess, sys
from pathlib import Path

root, name, weight, knots, rule = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3]), json.loads(Path(sys.argv[4]).read_text()), json.loads(Path(sys.argv[5]).read_text())
S = root / "src/agents_memory_ledger/engine/semantic"; sha = hashlib.sha256(weight.read_bytes()).hexdigest()
names = ["instinct", "judged_recall", "pieces", "said_before", "acting", "standalone"]; k = rule["less"]
up = lambda p: round(1 / (1 + math.exp(-(math.log(p / (1 - p)) + .5502 * k))), 4); on = lambda s: round(s + k, 4)
subprocess.run(["git", "-C", str(root), "checkout", "--", *(f"src/agents_memory_ledger/engine/semantic/{n}.py" for n in names), "tests/unit/test_instinct.py", ".gitattributes", ".gitignore"], check=True)
E2 = "3947ae4f25ac403316082b3ba9521a5969d6bf2954dc83f7c2701550b91b2fa2"


def edit(path, *pairs):
    t = path.read_text(encoding="utf-8")
    for a, b in pairs:
        assert t.count(a) == 1, (path.name, a, t.count(a)); t = t.replace(a, b)
    path.write_text(t, encoding="utf-8", newline="\n")


line = [f"({a:g}, {b:g})" for a, b in knots]; rows = [", ".join(line[i:i + 8]) for i in range(0, len(line), 8)]
edit(S / "instinct.py", (f'    "{E2}": 24,\n', f'    "{E2}": 24,\n    "{sha}": 24,\n'),
     ("SCALE = {}\n", f'SCALE = {{"{sha}": (\n    ' + ",\n    ".join(rows) + ")}\n"))
far = (*(float(x) for x in rule["far"]), *([k] if k else [])); up_ = name.upper()
edit(S / "judged_recall.py", (f'_INSTINCT_E2 = "{E2}"\n', f'_INSTINCT_E2 = "{E2}"\nINSTINCT_{up_} = "{sha}"  # trained on from it: training/runs/hard-20261226\n'),
     ('_SHOW = {("instinct-2b-int8", _INSTINCT_E2): .10,', f'_SHOW = {{("instinct-2b-int8", INSTINCT_{up_}): {up(rule["cut"])},\n         ("instinct-2b-int8", _INSTINCT_E2): .10,'),
     ('OVER_NAMES = {("instinct-2b-int8", _INSTINCT_E2): 3.0}', f'OVER_NAMES = {{("instinct-2b-int8", _INSTINCT_E2): 3.0, ("instinct-2b-int8", INSTINCT_{up_}): {on(rule["sure"])}}}'),
     ('FAR_BEHIND: dict[tuple, tuple] = {("instinct-2b-int8", _INSTINCT_E2): (8.0, 5.0)}', f'FAR_BEHIND: dict[tuple, tuple] = {{("instinct-2b-int8", _INSTINCT_E2): (8.0, 5.0), ("instinct-2b-int8", INSTINCT_{up_}): {far}}}'))
for f, was, own in (("pieces", ".40", up(rule["piece"])), ("said_before", ".40", up(rule["after"])), ("acting", "0.0", on(rule["act"])), ("standalone", "-0.10", -0.10)):
    var = "BAR" if f == "acting" else "CUT"; here = f'"{sha}"' if f == "standalone" else f"judged_recall.INSTINCT_{up_}"
    edit(S / f"{f}.py", (f'{var} = {{("instinct-2b-int8", "{E2}"): {was}}}', f'{var} = {{("instinct-2b-int8", "{E2}"): {was},\n       ("instinct-2b-int8", {here}): {own}}}'))
edit(S / "pieces.py", ("TWO: dict[tuple, tuple[float, float]] = {}", f'TWO: dict[tuple, tuple[float, float]] = {{("instinct-2b-int8", judged_recall.INSTINCT_{up_}): ({up(rule["two"])}, {up(rule["beside"])})}}'))
edit(S / "said_before.py", ("AGAIN: dict[tuple, tuple[float, float]] = {}", f'AGAIN: dict[tuple, tuple[float, float]] = {{("instinct-2b-int8", judged_recall.INSTINCT_{up_}): ({up(.50)}, {on(rule["low"])})}}'))
file = f"adapter-24l-{name}.safetensors"; shutil.copyfile(weight, root / "models/instinct-2b" / file)
edit(root / ".gitattributes", ("models/instinct-2b/adapter-24l-e2.safetensors binary\n", f"models/instinct-2b/adapter-24l-e2.safetensors binary\nmodels/instinct-2b/{file} binary\n"))
edit(root / ".gitignore", ("!/models/instinct-2b/adapter-24l-e2.safetensors\n", f"!/models/instinct-2b/adapter-24l-e2.safetensors\n!/models/instinct-2b/{file}\n"))
edit(root / "tests/unit/test_instinct.py", (f'    ("adapter-24l-e2.safetensors", 24, "{E2}"),\n', f'    ("adapter-24l-e2.safetensors", 24, "{E2}"),\n    ("{file}", 24, "{sha}"),\n'))
print(name, sha, rule)
