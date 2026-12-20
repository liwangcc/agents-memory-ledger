"""Verify SHA256 of lib_01..lib_30 against manifest.json and create strictly blinded audit files.

Blinded output contains ONLY:
- library id
- facts: (id, content, keywords)
- messages: (message_index, query)

Original labels (`wanted`), message categories (`kind`), and dev libraries (`lib_10`, `lib_20`, `lib_30`)
plus `lib_05` index 18 are completely excluded from blinded materials.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

RAW_DIR = Path("C:/aiprojects/hermes-optimization/memory/recall-race/finetune/data")
MANIFEST_PATH = Path("C:/aiprojects/agents-memory-ledger/training/runs/judge-q3r-0.6b-20261213-1/manifest.json")
AUDIT_DIR = Path("C:/aiprojects/agents-memory-ledger/training/recall/audit-20261213/gemini")
BLIND_DIR = AUDIT_DIR / "blinded"

EXCLUDED_LIBS = {"lib_10", "lib_20", "lib_30"}
EXCLUDED_MSGS = {("lib_05", 18)}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    expected_hashes = {}
    for entry in manifest["data"]["files"]:
        name = Path(entry["path"]).name
        if name.startswith("lib_") and name.endswith(".json"):
            expected_hashes[name] = entry["sha256"]

    assert len(expected_hashes) == 30, f"Expected 30 lib hashes in manifest, got {len(expected_hashes)}"

    BLIND_DIR.mkdir(parents=True, exist_ok=True)
    sha_report = {}
    mismatches = []

    total_libs = 0
    total_msgs = 0
    total_pairs = 0

    for n in range(1, 31):
        lib_id = f"lib_{n:02d}"
        fname = f"{lib_id}.json"
        path = RAW_DIR / fname
        if not path.is_file():
            raise FileNotFoundError(f"Missing raw file: {path}")
        actual = sha256_file(path)
        expected = expected_hashes[fname]
        ok = actual == expected
        sha_report[fname] = {"actual": actual, "expected": expected, "match": ok}
        if not ok:
            mismatches.append(fname)

        if lib_id in EXCLUDED_LIBS:
            continue

        raw = json.loads(path.read_text(encoding="utf-8"))
        facts_raw = raw["facts"]
        msgs_raw = raw["msgs"]
        assert len(facts_raw) == 24, f"{lib_id}: expected 24 facts, got {len(facts_raw)}"
        assert len(msgs_raw) == 36, f"{lib_id}: expected 36 msgs, got {len(msgs_raw)}"

        facts = []
        for idx, item in enumerate(facts_raw, 1):
            fid, content, kw = item
            assert fid == f"a{idx}", f"{lib_id}: unexpected fact id {fid}"
            facts.append({"id": fid, "content": content, "keywords": list(kw) if kw else []})

        msgs = []
        for idx, item in enumerate(msgs_raw):
            if (lib_id, idx) in EXCLUDED_MSGS:
                continue
            # item is [kind, query, wanted] -> STRIP kind and wanted!
            _, query, _ = item
            msgs.append({"message_index": idx, "query": query})

        blind_json = {"library": lib_id, "facts": facts, "messages": msgs}
        (BLIND_DIR / f"{lib_id}.json").write_text(
            json.dumps(blind_json, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )

        # Also write compact readable markdown for fast, accurate semantic reading
        lines = [f"# {lib_id} (Blinded Audit Material)", "", "## Facts (24)", ""]
        for f in facts:
            kw_str = ", ".join(f["keywords"]) if f["keywords"] else "(none)"
            lines.append(f"- **{f['id']}**: {f['content']} | *KW*: {kw_str}")
        lines.extend(["", f"## Messages ({len(msgs)})", ""])
        for m in msgs:
            lines.append(f"- **[{m['message_index']}]**: {m['query']}")
        (BLIND_DIR / f"{lib_id}.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

        total_libs += 1
        total_msgs += len(msgs)
        total_pairs += len(msgs) * len(facts)

    assert not mismatches, f"SHA256 mismatches: {mismatches}"
    assert total_libs == 27, f"Expected 27 libs, got {total_libs}"
    assert total_msgs == 971, f"Expected 971 msgs, got {total_msgs}"
    assert total_pairs == 23304, f"Expected 23304 pairs, got {total_pairs}"

    verification = {
        "manifest_path": str(MANIFEST_PATH),
        "raw_dir": str(RAW_DIR),
        "all_30_sha256_match": True,
        "excluded_libraries": sorted(EXCLUDED_LIBS),
        "excluded_messages": [{"library": l, "message_index": i} for l, i in sorted(EXCLUDED_MSGS)],
        "audit_scope": {"libraries": total_libs, "messages": total_msgs, "pairs": total_pairs},
        "files": sha_report,
    }
    (AUDIT_DIR / "sha256_verification.json").write_text(
        json.dumps(verification, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(f"OK: All 30 files match manifest SHA256.")
    print(f"Prepared blinded materials: {total_libs} libraries, {total_msgs} messages, {total_pairs} pairs.")


if __name__ == "__main__":
    main()
