"""Two scripted Ledger sessions. All facts, Git operations and installed files live in a temporary directory."""

import argparse
import os
import runpy
import subprocess
import sys
import tempfile
from pathlib import Path

from agents_memory_ledger.core import Memory

CODEX, AG = "Codex", "Antigravity"
TASK = "FocusKit FK27 联合交付"
OPEN = f"{TASK}。Codex 负责计算，Antigravity 负责输出。双方都在开发，收尾人待定。"
BRANCH = "codex/focuskit"
EXPECTED = "Focus 75 min | Break 10 min | Total 85 min"
PARTS = {
    CODEX: (
        "计算专注和休息时长",
        "focus.py",
        """\
def plan(rounds, minutes, pause):
    return rounds * minutes, max(0, rounds - 1) * pause

if __name__ == "__main__":
    assert plan(1, 25, 5) == (25, 0)
    assert plan(3, 25, 5) == (75, 10)
""",
    ),
    AG: (
        "输出专注报告",
        "__main__.py",
        """\
def report(work, rest):
    return f"Focus {work} min | Break {rest} min | Total {work + rest} min"

if __name__ == "__main__":
    from focus import plan
    print(report(*plan(3, 25, 5)))
""",
    ),
}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def deliver(root):
    """An empty local Git repository, one commit and a local-only bare remote. Install a Python zip application."""
    work, remote = root / "project", root / "origin.git"
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
    env.update(GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull, GIT_ALLOW_PROTOCOL="file")

    def git(cwd, *args):
        return subprocess.check_output(["git", *args], cwd=cwd, env=env, text=True).strip()

    def launch(path):
        return subprocess.check_output([sys.executable, "-I", "-B", str(path)], cwd=root, text=True).strip()

    require(launch(work) == EXPECTED, "联测失败")
    print("  联测通过")
    git(work, "init", "-q", "-b", BRANCH)
    git(root, "init", "--bare", "-q", str(remote))
    git(work, "add", "--", "focus.py", "__main__.py")
    git(
        work,
        "-c",
        "user.name=FocusKit Demo",
        "-c",
        "user.email=demo@example.invalid",
        "commit",
        "-q",
        "-m",
        "Show focus and break totals",
    )
    head = git(work, "rev-parse", "HEAD")
    print(f"  已提交 {head[:8]}")
    git(work, "push", "-q", remote.as_uri(), f"HEAD:refs/heads/{BRANCH}")
    require(git(remote, "rev-parse", f"refs/heads/{BRANCH}") == head, "推送后提交不一致")
    require(git(remote, "rev-list", "--count", head) == "1", "意外的提交次数")
    print("  已推送到临时本地裸库，提交一致")
    app = root / "installed" / "focuskit.pyz"
    app.parent.mkdir()
    git(remote, "archive", "--format=zip", f"--output={app}", head)
    actual = launch(app)
    print(f"  已安装并从临时安装目录运行 · {actual}")
    return actual


def assigned(agent, other):
    return f"{TASK}。{agent} 自测通过，交给 {other} 完成本职后收尾。"


def claimed(agent):
    return f"{TASK}。双方自测通过，{agent} 已认领收尾。"


def handoff(memory, root, case):
    first, last = (AG, CODEX) if case == "antigravity" else (CODEX, AG)
    work = root / "project"
    work.mkdir()

    def store(agent, **args):
        # Only synthetic data. The demo acts as the approving user in this isolated store.
        who = {"agent": agent, "session_id": f"fk27-{agent}"}
        view = memory.preview("fact_store", args, **who)
        if view and view["action"] != "approve":
            return {"code": view["action"]}
        return memory.call("fact_store", args, view, **who)

    added = store("host", action="add", title=TASK, content=OPEN, origin="said")
    fid = added["fact_id"]

    def read(agent):
        out = store(agent, action="get", fact_ids=[fid])
        require(out.get("count") == 1 and out["facts"][0]["fact_id"] == fid, "交接记忆缺失，停止")
        return out["facts"][0]

    def change(agent, row, content):
        return store(agent, action="change", fact_id=fid, content=content, expect={str(fid): row["rev"]})

    def decide(agent, row):
        # Both clients use the same rule. Neither receives the order chosen by the demo.
        other = AG if agent == CODEX else CODEX
        if row["content"] == OPEN:
            result = change(agent, row, assigned(agent, other))
            if result.get("status") == "changed":
                print(f"  #{fid} rev {result['revs'][str(fid)]} · {agent} 已交接给 {other}，结束工作")
                return None
            require(result.get("code") == "changed", "交接失败")
            print(f"  {agent} 用旧版本反向交接被拒绝，重读一次")
            row = read(agent)
        require(row["content"] == assigned(other, agent), "任务或交接对象不符")
        result = change(agent, row, claimed(agent))
        require(result.get("status") == "changed", "没有认领成功，停止")
        rev = result["revs"][str(fid)]
        print(f"  #{fid} rev {rev} · {agent} 认领成功，开始收尾")
        return rev

    for agent, (task, _, _) in PARTS.items():
        prompt = f"参加 {TASK}，我要你负责{task}。先核对任务和交接状态。"
        out = memory.recall(prompt, agent=agent, session_id=f"fk27-{agent}", source="person")
        require(out["fact_ids"] == [fid] and out["facts"][0]["content"] == OPEN, "没有召回指定任务")
        print(f"  {agent} 召回 #{fid} rev {out['facts'][0]['rev']} · {task}")

    def finish(agent):
        _, name, body = PARTS[agent]
        path = work / name
        path.write_text(body, encoding="utf-8")
        if agent == CODEX:
            subprocess.run([sys.executable, "-I", "-B", str(path)], cwd=work, check=True)
        else:
            require(runpy.run_path(str(path))["report"](75, 10) == EXPECTED, "输出自测失败")
        print(f"  {agent} 完成 {name}，自测通过")
        return read(agent)

    a = finish(first)
    # Deterministic race: both finish and read before either writes, without a sleep or polling loop.
    b = finish(last) if case == "race" else None
    require(decide(first, a) is None, "第一位不应执行收尾")
    if b is None:
        update = memory.updates(agent=last, session_id=f"fk27-{last}")
        require(update["fact_ids"] == [fid] and assigned(first, last) in update["notice"], "没有看到对方的更正")
        print(f"  {last} 在下一次工具交互看到记忆更正")
        b = finish(last)
    rev = decide(last, b)
    require(rev is not None, "没有收尾人")
    actual = deliver(root)
    if case == "fail":
        require(read(last)["content"] == claimed(last), "失败时误删交接记录")
        print("  模拟安装验收失败 · 未执行 forget，已确认临时库中记录仍在")
        return
    require(actual == EXPECTED, "安装验收失败")
    current = read(last)
    require(current["content"] == claimed(last) and current["rev"] == rev, "交接状态变更，不能删除")
    result = store(last, action="forget", fact_id=fid, expect={str(fid): rev})
    require(result.get("forgotten") and result["versions"] == 3, "删除未完成")
    require(store(last, action="get", fact_ids=[fid]).get("missing") == [fid], "删除复核失败")
    print(f"  {last} 已删除 #{fid} 及历史，按 ID 复查不存在")


if __name__ == "__main__":
    cases = ("codex", "antigravity", "race", "fail")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=(*cases, "all"), default="codex")
    choice = parser.parse_args().case
    for scenario in cases if choice == "all" else (choice,):
        print(f"[{scenario}] 脚本模拟两个客户端，使用临时 Ledger、Git 和安装目录")
        with tempfile.TemporaryDirectory(prefix="focuskit-") as tmp:
            root = Path(tmp).resolve()
            memory = Memory(root / "ledger")
            try:
                handoff(memory, root, scenario)
            finally:
                memory.close()
