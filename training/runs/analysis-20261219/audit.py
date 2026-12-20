"""Read-only cross-check of fixed outputs. No hypothetical scores or alternate policies."""
from collections import Counter
from pathlib import Path
import sys

from replay import (AUDIT, DEST, FIXTURES, LOCK, SUMMARY, Engine, FactRetriever, PublicText,
                    archive, file_sha, fixtures, fx, load, require, safe_to_show, sc, secret_in,
                    verify_or_save)

DIGEST = "4704bc753f663af285375822785b140f01173c1582ef99d1c64fa61ceebf28a0"


def check(temp):
    require(file_sha(DEST / "summary.json") == DIGEST and file_sha(AUDIT / "summary.json") == SUMMARY and
            file_sha(sc.OUT / "fixtures.json") == FIXTURES, "result or fixture drift")
    records = load(DEST / "summary.json")
    require(file_sha(LOCK) == records["frozen_sha256"], "policy drift")
    prior = load(AUDIT / "summary.json")
    groups = fixtures(temp / "ledger-eval-20261218/fixtures.json")
    output = {}
    for suite, record in records["public"].items():
        path = DEST / (suite + ".json")
        require(file_sha(path) == records["files"][path.name], "outputs drift")
        results = load(path)["rows"]
        canonical = (lambda k: k.partition("P")[0]) if suite == "lme" else (lambda k: k)
        metrics, reasons, recovered, counts, segments = Counter(), Counter(), Counter(), Counter(), []
        gate = Counter()
        for _, part, docs, rows in archive.packs(temp, groups, [suite]):
            path = AUDIT / "public-rows" / f"{suite}-{part}.json"
            require(file_sha(path) == prior["receipts"][path.relative_to(AUDIT).as_posix()], "receipt drift")
            native = load(path)["rows"]
            facts = {k: body for k, _, body, _ in docs}
            bm25 = fx.index(facts)
            retriever = FactRetriever(PublicText())
            segment = Counter()
            for row in rows:
                key, refs = row["key"], set(row["targets"])
                old = native[key]
                ids = results[key]["ids"]
                require(len(set(ids)) == len(ids) <= 5 and ids[:len(old["shown"])] == old["shown"], "prefix loss")
                require(not set(ids) & set(results[key]["remaining_pointers"]), "pointer duplication")
                if suite == "locomo" and not refs:
                    metrics.update(unlabelled=1, unlabelled_with_text=int(bool(ids)), unlabelled_bodies=len(ids))
                    continue
                match = lambda items: {canonical(k) for k in items}.intersection(refs)
                hits = match(ids)
                orig = match(old["shown"])
                require(orig <= hits, "baseline loss")
                metrics.update(hit=int(bool(hits)), found=len(hits), bodies=len(ids), n=1,
                               all=int(bool(refs) and hits == refs), extra=len(ids)-len(hits),
                               noise_rows=int(not refs and bool(ids)), answerable=int(bool(refs)))
                if suite == "lme":
                    metrics.update(latest_hit=int(row["latest"] in hits))
                if not refs:
                    continue
                segment.update(daily=int(bool(orig)), challenge=int(bool(hits)),
                               leader=int(bool(match(row["peers"][record["reference"]][:5]))))
                if orig:
                    continue
                reason = next((label for label, pool in [
                    ("tail", old["tail"]), ("pointer", old["pointers"]),
                    ("scored", old["first"] + old.get("second", []))] if match(pool)), "not_scored")
                if hits:
                    recovered[reason] += 1
                    continue
                reasons[reason] += 1
                # Count reachable gold only after scoring. This upper bound cannot be used as a decision rule.
                q = row["q"]
                available = [*old["first"], *old["pointers"], *bm25(q, 5)]
                if not match(available):
                    counts["no_supplement_candidate"] += 1
                elif (not Engine._asks(q) or secret_in(q) or not any(
                      safe_to_show(facts[k]) and (k in old["base"] or retriever.names_fit(
                          q, dict(content=facts[k], tags="keywords: " + k)))
                      for k in available if canonical(k) in refs)):
                    counts["ineligible"] += 1
                    if not Engine._asks(q) or secret_in(q):
                        gate["query"] += 1
                    elif not any(safe_to_show(facts[k]) for k in available if canonical(k) in refs):
                        gate["text"] += 1
                    else:
                        gate["names_fit"] += 1
                elif len(old["shown"]) == 5:
                    counts["native_already_full"] += 1
                else:
                    counts["eligible_with_room"] += 1
            if suite == "locomo":
                segments.append(dict(segment))
        reference = record["metrics"]["challenge"]
        require(all(reference[k] == v for k, v in metrics.items()) and sum(counts.values()) ==
                sum(reasons.values()) == metrics["answerable"] - metrics["hit"], "scoring discrepancy")
        require(sum(recovered.values()) == record["paired"]["gained_daily"], "net mismatch")
        require(sum(gate.values()) == counts["ineligible"], "gate accounting")
        output[suite] = dict(recovered=recovered, remaining=reasons, remaining_by_access=counts, gate=gate,
                             ceiling_with_fixed_native_prefix=metrics["hit"] + counts["eligible_with_room"],
                             conversations=segments)
    return dict(summary_sha256=DIGEST, suites=output)


if __name__ == "__main__":
    result = check(Path(sys.argv[1]))
    if sys.platform == "win32":
        short = {k: {key: val for key, val in v.items() if key != "gate"} for k,v in result["suites"].items()}
        verify_or_save(DEST / "audit.json", dict(summary_sha256=DIGEST, suites=short))
        verify_or_save(DEST / "gates.json", dict(summary_sha256=DIGEST,
                       gates={k: val["gate"] for k, val in result["suites"].items()}))
    else:
        verify_or_save(DEST / "audit-wsl.json", result)
    print("AUDIT OK", result)
