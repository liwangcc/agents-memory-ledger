"""Count direct private engine/provider references in one or more Ledger checkouts.

    python tools/count_engine_access.py <old checkout> <current checkout>

This measures source occurrences under src/, excluding the generated engine. Receiver names
are kept fixed across revisions so the original count of 112 is reproducible.
"""
import ast
import sys
from collections import Counter
from pathlib import Path

ENGINE = {"provider", "self.provider", "orig", "_orig", "self._engine", "self._engine._orig", "engine"}
EXTENDED = ENGINE | {"store", "self._store", "provider.store", "provider._store", "_orig_text"}


def count(root: Path):
    attributes = Counter()
    dynamic = 0
    for path in (root / "src").rglob("*.py"):
        if "engine/holographic/" in path.as_posix():
            continue
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8-sig"))):
            if isinstance(node, ast.Attribute) and node.attr.startswith("_") and not node.attr.startswith("__"):
                attributes[ast.unparse(node.value)] += 1
            if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr"
                    and len(node.args) >= 2 and ast.unparse(node.args[0]) in EXTENDED
                    and isinstance(node.args[1], ast.Constant) and str(node.args[1].value).startswith("_")):
                dynamic += 1
    return sum(attributes[k] for k in ENGINE), sum(attributes[k] for k in EXTENDED), dynamic


if __name__ == "__main__":
    for root in map(Path, sys.argv[1:] or ["."]):
        narrow, broad, dynamic = count(root)
        print(f"{root}: engine/provider={narrow}, including store/text={broad}, literal getattr={dynamic}")
