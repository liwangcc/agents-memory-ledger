"""Manage per-library judgment validation, progress tracking, and freezing independent.jsonl."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

AUDIT_DIR = Path("C:/aiprojects/agents-memory-ledger/training/recall/audit-20261213/gemini")
BLIND_DIR = AUDIT_DIR / "blinded"
PER_LIB_DIR = AUDIT_DIR / "per_lib"
PROGRESS_PATH = AUDIT_DIR / "progress.json"
INDEPENDENT_PATH = AUDIT_DIR / "independent.jsonl"
INDEPENDENT_SHA_PATH = AUDIT_DIR / "independent.sha256"

VALID_FACT_IDS = {f"a{i}" for i in range(1, 25)}
VALID_FACT_ORDER = [f"a{i}" for i in range(1, 25)]
TRAIN_LIBS = [f"lib_{n:02d}" for n in range(1, 31) if n not in (10, 20, 30)]


def expected_msg_indices(lib_id: str) -> list[int]:
    blind = json.loads((BLIND_DIR / f"{lib_id}.json").read_text(encoding="utf-8"))
    return [m["message_index"] for m in blind["messages"]]


def validate_lib_file(lib_id: str) -> list[dict]:
    path = PER_LIB_DIR / f"{lib_id}.jsonl"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}")
    rows = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip():
            continue
        obj = json.loads(raw)
        if obj.get("library") != lib_id:
            raise ValueError(f"{lib_id}:{line_no} wrong library {obj.get('library')}")
        if not isinstance(obj.get("message_index"), int):
            raise ValueError(f"{lib_id}:{line_no} invalid message_index")
        yes = obj.get("yes")
        unc = obj.get("uncertain")
        if not isinstance(yes, list) or not isinstance(unc, list):
            raise ValueError(f"{lib_id}:{line_no} yes/uncertain must be lists")
        if not set(yes) <= VALID_FACT_IDS or not set(unc) <= VALID_FACT_IDS:
            raise ValueError(f"{lib_id}:{line_no} invalid fact id")
        if len(yes) != len(set(yes)) or len(unc) != len(set(unc)):
            raise ValueError(f"{lib_id}:{line_no} duplicate fact ids")
        if set(yes) & set(unc):
            raise ValueError(f"{lib_id}:{line_no} overlap between yes and uncertain: {set(yes) & set(unc)}")
        if obj.get("reviewed_count") != 24:
            raise ValueError(f"{lib_id}:{line_no} reviewed_count must be 24")
        notes = obj.get("notes", {})
        if not isinstance(notes, dict):
            raise ValueError(f"{lib_id}:{line_no} notes must be dict")
        # Sort yes and uncertain canonically
        order_map = {fid: i for i, fid in enumerate(VALID_FACT_ORDER)}
        obj["yes"] = sorted(yes, key=lambda x: order_map[x])
        obj["uncertain"] = sorted(unc, key=lambda x: order_map[x])
        rows.append(obj)

    expected = expected_msg_indices(lib_id)
    got = [r["message_index"] for r in rows]
    if sorted(got) != expected or len(got) != len(expected):
        missing = sorted(set(expected) - set(got))
        extra = sorted(set(got) - set(expected))
        raise ValueError(f"{lib_id}: message_index mismatch. missing={missing}, extra={extra}")
    rows.sort(key=lambda r: r["message_index"])
    return rows


def update_progress(stage: str = "phase1_blind_audit", unblinded: bool = False) -> dict:
    completed = []
    pending = []
    reviewed_msgs = 0
    yes_pairs = 0
    unc_pairs = 0

    for lib_id in TRAIN_LIBS:
        path = PER_LIB_DIR / f"{lib_id}.jsonl"
        if path.is_file():
            rows = validate_lib_file(lib_id)
            completed.append(lib_id)
            reviewed_msgs += len(rows)
            yes_pairs += sum(len(r["yes"]) for r in rows)
            unc_pairs += sum(len(r["uncertain"]) for r in rows)
        else:
            pending.append(lib_id)

    frozen = INDEPENDENT_PATH.is_file() and INDEPENDENT_SHA_PATH.is_file()
    progress = {
        "auditor": "gemini",
        "stage": stage,
        "scope": {"libraries": 27, "messages": 971, "pairs": 23304},
        "completed_libraries": completed,
        "pending_libraries": pending,
        "completed_count": {
            "libraries": len(completed),
            "messages": reviewed_msgs,
            "pairs": reviewed_msgs * 24,
        },
        "coverage_ratio": round(reviewed_msgs / 971, 6),
        "blind_summary_so_far": {
            "yes_pairs": yes_pairs,
            "uncertain_pairs": unc_pairs,
            "no_pairs": reviewed_msgs * 24 - yes_pairs - unc_pairs,
        },
        "independent_frozen": frozen,
        "unblinded_comparison_started": unblinded,
        "remaining_tasks": (
            []
            if stage == "completed"
            else (
                [f"Blind semantic audit of {len(pending)} remaining libraries"]
                if pending
                else (
                    ["Freeze independent.jsonl and compute SHA256"]
                    if not frozen
                    else ["Unblinded comparison, bias analysis, and final report"]
                )
            )
        ),
    }
    PROGRESS_PATH.write_text(json.dumps(progress, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return progress


def freeze() -> None:
    if INDEPENDENT_PATH.is_file():
        raise RuntimeError(f"Refusing to overwrite already-frozen {INDEPENDENT_PATH}")
    all_rows = []
    for lib_id in TRAIN_LIBS:
        all_rows.extend(validate_lib_file(lib_id))
    assert len(all_rows) == 971, f"Expected 971 rows, got {len(all_rows)}"
    lines = [
        json.dumps(
            {
                "library": r["library"],
                "message_index": r["message_index"],
                "yes": r["yes"],
                "uncertain": r["uncertain"],
                "reviewed_count": 24,
                "notes": r.get("notes", {}),
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        for r in all_rows
    ]
    content = "\n".join(lines) + "\n"
    INDEPENDENT_PATH.write_text(content, encoding="utf-8", newline="\n")
    digest = hashlib.sha256(INDEPENDENT_PATH.read_bytes()).hexdigest()
    INDEPENDENT_SHA_PATH.write_text(f"{digest}  independent.jsonl\n", encoding="utf-8", newline="\n")
    update_progress(stage="phase2_frozen", unblinded=False)
    print(f"FROZEN {INDEPENDENT_PATH} ({len(all_rows)} lines)")
    print(f"SHA256: {digest}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", nargs="*", help="Validate specific libraries (or all completed)")
    parser.add_argument("--freeze", action="store_true", help="Freeze independent.jsonl and write SHA256")
    args = parser.parse_args()

    PER_LIB_DIR.mkdir(parents=True, exist_ok=True)
    if args.freeze:
        freeze()
        return
    if args.check:
        for lib_id in args.check:
            rows = validate_lib_file(lib_id)
            yes_c = sum(len(r["yes"]) for r in rows)
            unc_c = sum(len(r["uncertain"]) for r in rows)
            print(f"{lib_id}: OK ({len(rows)} msgs, {yes_c} YES, {unc_c} UNCERTAIN)")
    prog = update_progress()
    print(
        f"Progress: {prog['completed_count']['libraries']}/27 libs, "
        f"{prog['completed_count']['messages']}/971 msgs ({prog['coverage_ratio']*100:.1f}%)"
    )


if __name__ == "__main__":
    main()
