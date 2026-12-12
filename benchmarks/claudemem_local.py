import json
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request

from locomo_local import prepare

t = pathlib.Path(tempfile.gettempdir()) / "aml-cross12"
root = pathlib.Path(tempfile.mkdtemp(prefix="aml-cm-"))
root.mkdir(exist_ok=True)
env = {
    k: v
    for k, v in os.environ.items()
    if k.upper() in ("SYSTEMROOT", "PATH", "TEMP", "TMP", "WINDIR", "COMSPEC", "PATHEXT")
}
env.update(
    HOME=str(root),
    USERPROFILE=str(root),
    APPDATA=str(root),
    LOCALAPPDATA=str(root),
    CLAUDE_MEM_DATA_DIR=str(root / ".claude-mem"),
    CLAUDE_MEM_WORKER_PORT="47962",
    CLAUDE_MEM_WORKER_HOST="127.0.0.1",
    CLAUDE_MEM_CHROMA_ENABLED="false",
    CLAUDE_MEM_TELEMETRY="false",
)


def api(route, obj=None):
    req = urllib.request.Request(
        "http://127.0.0.1:47962/api/" + route,
        data=json.dumps(obj).encode() if obj else None,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=8) as res:
        return json.load(res)


def longmemeval():
    from lme_cases import cases, run_cases

    def retrieve(project, facts, question):
        mapping = {}
        for key, text in facts.items():
            r = api("memory/save", {"text": text, "title": key, "project": project})
            mapping[str(r["id"])] = key
        assert len(mapping) == len(facts)
        before = time.perf_counter()
        result = api("search?" + urllib.parse.urlencode({"query": question, "project": project, "limit": 5}))
        ms = (time.perf_counter() - before) * 1000
        body = result["content"][0]["text"]
        assert not result.get("isError")
        return [mapping[i] for i in re.findall(r"(?m)^\| #(\d+) ", body)[:5]], ms

    run_cases(cases(t / "longmemeval_s_cleaned.json"), "results/full-local/lme-claudemem.jsonl", retrieve)


with open(root / "log", "w") as out:
    p = subprocess.Popen(
        [t / "package/bin/bun.exe", t / "package/plugin/scripts/worker-service.cjs", "--daemon"],
        cwd=root,
        env=env,
        stdout=out,
        stderr=out,
    )
    try:
        time.sleep(15)
        print(p.poll(), flush=True)
        if p.poll() is None:
            assert api("health")["pid"] == p.pid
            if sys.argv[1:] == ["lme"]:
                longmemeval()
                sys.exit(0)
            index = int(sys.argv[1]) if len(sys.argv) > 1 else 0
            fixture = prepare(json.loads((t.parent / "aml-locomo10.json").read_bytes())[index])
            mapping = {}
            for f in fixture["facts"]:
                response = api("memory/save", {"text": f["content"], "title": f["id"], "project": "demo"})
                mapping[str(response["id"])] = f["id"]
            assert len(mapping) == len(fixture["facts"])
            rows = []
            for q in fixture["queries"]:
                before = time.perf_counter()
                result = api("search?" + urllib.parse.urlencode({"query": q["text"], "project": "demo", "limit": 5}))
                elapsed = (time.perf_counter() - before) * 1000
                body = result["content"][0]["text"]
                if len(rows) < 2:
                    print(body[:450])
                ids = re.findall(r"(?m)^\| #(\d+) ", body)
                assert not result.get("isError")
                rows.append(
                    {
                        "qid": q["id"],
                        "gold": q["gold"],
                        "category": q["category"],
                        "shown": [mapping[i] for i in ids[:5]],
                        "ms": elapsed,
                        "preview": body[:80],
                    }
                )
            print(sum(bool(r["shown"]) for r in rows))
            pathlib.Path(f"results/locomo-dated-{index}-claudemem.json").write_text(
                json.dumps({"rows": rows}, indent=1)
            )
    finally:
        if p.poll() is None:
            p.terminate()
            p.wait()
