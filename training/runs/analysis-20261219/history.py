"""One historical regression using the fixed development replay protocol and top-five prefix."""
from challenge import DEST, LOCK, PROFILE, dev_inputs, file_sha, load, require, sc, sources, supplement
from replay import COMPARISON, verify_or_save
from evaluate_20261218 import fingerprint, historical
import judge


def main():
    record = load(LOCK)
    require(file_sha(LOCK) == "ff02eef8f0c02d52f8205ee5f03eb1058212e28114811131f6dcfa5f5d7f1ad6"
            and record["sources"] == sources(), "policy drift")
    rows, _ = historical()
    path = sc.OUT / "evaluation" / PROFILE / "history.json"
    require(file_sha(sc.OUT / "comparison.json") == COMPARISON and
            file_sha(path) == load(sc.OUT / "comparison.json")["results_sha256"][path.relative_to(sc.OUT).as_posix()],
            "historical result drift")
    raw = load(path)
    require(raw["signature"]["inputs_sha256"] == fingerprint(rows) and
            raw["signature"]["adapter_sha256"] == record["adapter"], "historical inventory drift")
    original, challenge = {}, {}
    for r in rows:
        key = r["key"]
        args = dev_inputs(r, raw["logits"][key])
        original[key] = args["shown"]
        require(original[key] == raw["results"]["0.5"]["full"][key][:5], "daily mismatch")
        result, _ = supplement(**args, **record["params"])
        require(result[:len(original[key])] == original[key] and len(set(result)) == len(result) <= 5, "prefix or cap")
        challenge[key] = result
    groups = {g: [row for row in rows if row["group"] == g] for g in ("test", "tasks")}
    groups["without_T12"] = [r for r in groups["tasks"] if r["key"] != "task:T12"]
    output = dict(frozen_sha256=file_sha(LOCK), historical_sha256=file_sha(path),
                  metrics={k: {g: judge.metrics(rs, full) for g, rs in groups.items()}
                           for k, full in (("daily", original), ("challenge", challenge))})
    verify_or_save(DEST / "history.json", output)
    print("HISTORY OK", output["metrics"])


if __name__ == "__main__":
    main()
