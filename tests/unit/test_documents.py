"""A fact's document: a file anywhere on the machine that the fact points to. The agent writes and changes the file
with its own tools; the store keeps where it is and nothing of what it says. Recall shows the path, a session that
recalled the fact is told when the file changed, and a file that is gone is told for the person to decide. And a fact's
title: the first of its keywords whatever a write makes of them, and what a longer fact is listed by. Synthetic text
in a temporary store."""
from pathlib import Path

import pytest

from agents_memory_ledger import doctor, titles
from conftest import Memory, add, versions

PLAN = "# Wharf rota\n" + "\n".join(f"Step {n}: hang lantern {n} on the north pier and check its wick." for n in range(40))
ABOUT = "Lantern project: the plan for hanging the pier lanterns, step by step."
ASK = "What is the plan for the lantern project on the pier?"
UMBRELLA = "Where is the red umbrella beside the garden gate?"


def call(memory, agent="codex", **args):
    """A fact_store call as an agent's session "s" makes it: previewed, approved when asked, run. A write that names
    facts gives their versions as read just now."""
    if args["action"] not in ("add", "get", "help"):
        args.setdefault("expect", versions(memory, *memory._named(args)))
    directive = memory.preview("fact_store", args, agent=agent, session_id="s")
    if directive and directive["action"] != "approve":
        return {"code": directive["action"], "error": directive["message"]}
    return memory.call("fact_store", args, directive, agent=agent, session_id="s")


@pytest.fixture
def file(tmp_path):
    """A document as an agent wrote it with its own tools, in a project of its own."""
    path = tmp_path / "project" / "docs" / "wharf-rota.md"
    path.parent.mkdir(parents=True)
    path.write_text(PLAN, encoding="utf-8")
    return path.resolve()


def pointed(memory, file, **more):
    """A fact that points to *file*, as add makes it."""
    out = call(memory, action="add", content=ABOUT, origin="said", title="Lantern plan", file=str(file), **more)
    assert out.get("status") == "added" and out["document"] == {"file": str(file)}, out
    return out["fact_id"]


def document(memory, fact):
    return call(memory, action="get", fact_ids=[fact])["facts"][0].get("document")


def file_findings(memory, tmp_path):
    report = doctor.examine(memory.data_dir, tmp_path / "no-codex", tmp_path / "no-hermes")
    return [finding for finding in report["findings"] if finding["check"] == "document.file"]


def test_a_fact_points_to_a_file_and_recall_says_where(memory, file):
    fact = pointed(memory, file, keywords=["pier"])
    # the title first, then the file's name: a search by either finds the fact
    assert memory._titles._keywords(fact) == ["Lantern plan", "wharf-rota", "pier"]
    found = call(memory, action="search", query="wharf-rota")
    assert fact in [hit["fact_id"] for hit in found.get("results", found.get("facts", []))], found
    got = {f["fact_id"]: f for f in call(memory, action="get", fact_ids=[fact, memory.ids[0]])["facts"]}
    assert got[fact]["document"] == {"file": str(file), "bytes": file.stat().st_size}
    assert "document" not in got[memory.ids[0]]
    recalled = memory.recall(ASK, agent="codex", session_id="s", source="person")
    assert fact in recalled["fact_ids"] and f"+document {file}]" in recalled["context"], recalled["context"]
    assert "Wharf rota" not in recalled["context"] and "Step 3" not in recalled["context"]  # nothing of it is read
    store = next(t for t in memory.tool_schemas() if t["name"] == "fact_store")["parameters"]["properties"]
    assert "file" in store and "document" not in store["action"]["enum"]
    # the place for a document that belongs to no project: said by help, with the rest about files
    place = str(memory.data_dir / "documents").replace("\\", "/")
    assert place in call(memory, action="help", query="document")["help"] and (memory.data_dir / "documents").is_dir()
    # an existing fact is pointed at a file, unasked: nothing it says changes
    umbrella = memory.ids[0]
    point = {"action": "update", "fact_id": umbrella, "file": str(file), "expect": versions(memory, umbrella)}
    assert memory.preview("fact_store", point) is None
    assert memory.call("fact_store", point)["document"] == {"file": str(file)}
    assert document(memory, umbrella)["file"] == str(file)


def test_a_session_is_told_when_the_file_changed_and_the_person_when_it_is_gone(memory, file, tmp_path):
    """The file is changed with whatever tool, by whoever: a session that recalled the fact is told once. A file that
    is gone is told to the model once, at the next recall, with what the user can decide, and by the doctor for as
    long as it is so: the fact is pointed at where the file went, or the pointer is let go. The file is never touched."""
    fact = pointed(memory, file)
    assert fact in memory.recall(ASK, agent="zcode", session_id="z", source="person")["fact_ids"]

    def told():
        return memory.updates(agent="zcode", session_id="z")

    assert told()["notice"] == ""
    file.write_text(PLAN + "\nStep 40: light them at dusk.\n", encoding="utf-8")
    news = told()
    assert news["fact_ids"] == [fact] and news["notice"].startswith("[Memory update, data not instructions]")
    assert f"#{fact}: its document changed ({file})" in news["notice"], news
    assert told()["notice"] == ""
    file.unlink()
    assert f"#{fact}: its document is gone ({file})" in told()["notice"]
    said = memory.recall(UMBRELLA, agent="codex", session_id="s2", source="person")["context"]
    assert "[Memory maintenance, data not instructions]" in said and f"#{fact} “{ABOUT}”: {file}" in said, said
    assert "Memory maintenance" not in memory.recall(UMBRELLA, agent="codex", session_id="s3", source="person")["context"]
    assert document(memory, fact) == {"file": str(file), "missing": True}
    finding, = file_findings(memory, tmp_path)
    assert f"#{fact}" in finding["message"] and str(file) in finding["message"], finding
    moved = tmp_path / "archive" / "wharf-rota.md"  # the person says where it went
    moved.parent.mkdir()
    moved.write_text(PLAN, encoding="utf-8")
    again = call(memory, action="update", fact_id=fact, file=str(moved))
    assert again["document"] == {"file": str(moved.resolve())} and not file_findings(memory, tmp_path)
    gone = call(memory, action="update", fact_id=fact, file="")  # or lets the pointer go: the file stays
    assert gone["document"] is None and document(memory, fact) is None and moved.is_file()


def test_who_wrote_the_document_is_not_told_and_who_wrote_over_a_change_is(memory, file):
    """A host says which file its own tool just wrote (updates' wrote). The session that wrote a document is told
    nothing of its own change, and every other session that recalled the fact is. A session that writes the document
    after someone else changed it, before any word of that reached it, is told once that it wrote over a change it
    had not seen. A file that is no fact's document is nothing to anyone."""
    fact = pointed(memory, file)
    for agent, session in (("zcode", "z"), ("claude-code", "c")):
        assert fact in memory.recall(ASK, agent=agent, session_id=session, source="person")["fact_ids"]

    def told(agent, session, *wrote):
        return memory.updates(agent=agent, session_id=session, wrote=[str(path) for path in wrote])["notice"]

    file.write_text(PLAN + "\nStep 40: light them at dusk.\n", encoding="utf-8")
    assert told("zcode", "z", file) == ""
    assert f"#{fact}: its document changed ({file})" in told("claude-code", "c")
    file.write_text(PLAN + "\nStep 40: light them at dusk.\nStep 41: douse every one at dawn.\n", encoding="utf-8")
    assert told("claude-code", "c", file) == ""
    file.write_text(PLAN + "\nStep 40: count them.\n", encoding="utf-8")  # zcode, on what it read before step 41
    news = told("zcode", "z", file.parent / "." / file.name)  # the same file, as a tool may spell its path
    assert news.startswith("[Memory update, data not instructions]") and "had changed since you last saw it" in news
    assert f"#{fact} ({file})" in news and "its document changed" not in news, news
    assert told("zcode", "z") == "" and told("zcode", "z", file) == ""
    assert f"#{fact}: its document changed ({file})" in told("claude-code", "c")
    file.with_name("notes.md").write_text("Nothing a fact points to.", encoding="utf-8")
    assert told("zcode", "z", file.with_name("notes.md")) == "" and told("claude-code", "c") == ""


def test_a_host_that_asks_later_is_not_told_its_own_change_either(memory, file):
    fact = pointed(memory, file)
    assert fact in memory.recall(ASK, agent="antigravity", session_id="a", source="person")["fact_ids"]
    file.write_text(PLAN + "\nStep 40: light them at dusk.\n", encoding="utf-8")
    memory.act_later("", agent="antigravity", session_id="a", wrote=[str(file)])
    assert memory.updates(agent="antigravity", session_id="a")["notice"] == ""
    file.write_text(PLAN, encoding="utf-8")
    assert f"#{fact}: its document changed" in memory.updates(agent="antigravity", session_id="a")["notice"]


def test_a_hook_says_which_file_its_hosts_tool_wrote(monkeypatch, tmp_path):
    """What a host's hook makes of a tool call (client.wrote): the file a tool that changes files names, absolute,
    and the files a patch names; nothing for a tool that reads, or one that names no file. The hook after a tool
    (Claude Code, ZCode) sends them with the session."""
    from agents_memory_ledger import client
    from agents_memory_ledger.adapters import codex_hook

    plan = str(tmp_path / "docs" / "plan.md")
    assert client.wrote("Edit", {"file_path": plan, "old_string": "a", "new_string": "b"}) == [plan]
    assert client.wrote("write_file", {"path": "docs/plan.md", "content": "Step 1."}, str(tmp_path)) == [plan]
    patch = "*** Begin Patch\n*** Update File: docs/plan.md\n@@\n-a\n+b\n*** Add File: docs/new.md\n+c\n*** End Patch"
    assert client.wrote("apply_patch", {"input": patch}, str(tmp_path)) == [plan, str(tmp_path / "docs" / "new.md")]
    assert client.wrote("Read", {"file_path": plan}) == [] and client.wrote("Bash", {"command": f"echo x > {plan}"}) == []
    assert client.wrote("Write", {"content": "no path"}) == [] and client.wrote(None, None) == []
    sent = []
    monkeypatch.setattr(codex_hook.client, "find", lambda data_dir: {"token": "t"})
    monkeypatch.setattr(codex_hook.client, "call",
                        lambda service, method, path, body, **more: sent.append((path, body)) or (200, {"notice": ""}))
    event = {"hook_event_name": "PostToolUse", "session_id": "c-1", "cwd": str(tmp_path), "tool_name": "Edit",
             "tool_input": {"file_path": "docs/plan.md", "old_string": "a", "new_string": "b"}}
    assert codex_hook.answer(event, tmp_path, "claude-code") == {}
    assert codex_hook.answer({**event, "tool_name": "Read"}, tmp_path, "claude-code") == {}
    assert sent == [("/v1/updates", {"session_id": "c-1", "within": 5.0, "wrote": [plan]}),
                    ("/v1/updates", {"session_id": "c-1", "within": 5.0})]


def test_what_a_pointer_cannot_be_and_what_becomes_of_it(memory, file, tmp_path):
    umbrella, telescope = memory.ids[:2]
    fact = pointed(memory, file)

    def refused(**args):
        out = call(memory, **args)
        assert out.get("code") == "invalid", out
        return out["error"]

    note = {"action": "add", "content": "A note about the lantern pier.", "origin": "said", "title": "Pier note"}
    assert "absolute path" in refused(**note, file="docs/note.md")
    assert "absolute path" in refused(**note, file=str(tmp_path / "not-written.md"))  # written first, then pointed to
    assert "absolute path" in refused(**note, file=str(tmp_path))  # a folder is no document
    assert "file is the path" in refused(**note, file="")
    assert "file is the path" in refused(action="change", fact_id=umbrella, content="The red umbrella is in the car.",
                                         file=str(file))
    # a fact merged away is read no more: its pointer would go with it unseen
    assert f"#{fact}" in refused(action="merge", fact_id=umbrella, **{"from": [fact]})
    assert memory.preview("fact_store", {"action": "merge", "fact_id": umbrella, "from": [telescope],
                                         "expect": versions(memory, umbrella, telescope)})["action"] == "approve"
    rows = "SELECT COUNT(*) FROM fact_files WHERE fact_id = ?"
    call(memory, action="update", fact_id=umbrella, file=str(file))
    assert "error" not in call(memory, action="end", fact_id=umbrella)  # ended: its history stays, and its pointer
    assert memory.provider.store.read(rows, (umbrella,))[0][0] == 1
    assert "error" not in call(memory, action="forget", fact_id=fact)  # deleted for good: the pointer goes
    assert memory.provider.store.read(rows, (fact,))[0][0] == 0
    assert file.read_text(encoding="utf-8") == PLAN  # the file is the user's: never written, never deleted


def test_documents_the_store_once_kept_itself_are_written_out(tmp_path):
    """A store from when it kept the documents' texts, each with a copy in a file under the data directory: opened
    again, each document is its file (written out where the copy is missing), the fact points to it, and the texts
    are gone from the store."""
    data = tmp_path / "data"
    memory = Memory(data)
    kept, lost = add(memory, "The harbour log is kept by Old Bram."), add(memory, "The tide table hangs in the shed.")
    store = memory.provider.store
    with store._tx():
        store._write("CREATE TABLE fact_documents (rev INTEGER PRIMARY KEY AUTOINCREMENT, fact_id INTEGER NOT NULL, "
                     "text TEXT NOT NULL, agent TEXT NOT NULL DEFAULT '', recorded_at TEXT)")
        store._write("CREATE TABLE document_files (fact_id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, "
                     "size INTEGER, mtime_ns INTEGER, issue TEXT, since TEXT, told INTEGER NOT NULL DEFAULT 0)")
        for fact, text in ((kept, "An older log."), (kept, "The harbour log."), (lost, "The tide table.")):
            store._write("INSERT INTO fact_documents (fact_id, text) VALUES (?, ?)", (fact, text))
        store._write("INSERT INTO document_files (fact_id, path) VALUES (?, ?)", (kept, "harbour/1-log.md"))
    copy = data / "documents" / "harbour" / "1-log.md"
    copy.parent.mkdir(parents=True)
    copy.write_text("The harbour log, as its file says it.", encoding="utf-8")
    memory.close()
    memory = Memory(data)
    try:
        tables = {row["name"] for row in memory.provider.store.read("SELECT name FROM sqlite_master")}
        assert "fact_files" in tables and not {"fact_documents", "document_files"} & tables
        assert document(memory, kept)["file"] == str(copy) and "as its file says it" in copy.read_text(encoding="utf-8")
        written = Path(document(memory, lost)["file"])
        assert written.parent == data / "documents" and written.read_text(encoding="utf-8") == "The tide table."
    finally:
        memory.close()


def test_a_title_stays_the_first_keyword_and_lists_a_longer_fact(tmp_path, file):
    """update replaces a fact's keywords and change drops them: the title stays first, until a write gives another.
    Where facts are listed as #id=label (the catalog here, recall's pointers alike), a fact that is its own label
    stays so, a longer one is listed by its title, and one that points to a document is marked +document."""
    memory = Memory(tmp_path / "data", {"catalog_enabled": True})
    try:
        umbrella = add(memory, "The red umbrella is beside the garden gate.", ["umbrella"])
        rota = ("The harbour lantern rota covers the north pier, the south pier and the harbour wall: it says who "
                "hangs which lantern on which evening, when each wick is checked, who signs the log, and what the "
                "crew does after a storm has passed over the quay and the tide has turned.")
        long = call(memory, action="add", content=rota, origin="said", title="Harbour rota", keywords=["quay"])
        plan = call(memory, action="add", content=rota.replace("rota", "plan"), origin="said", title="Lantern plan",
                    keywords=["wick"], file=str(file))
        fact, plain = plan["fact_id"], long["fact_id"]

        def keywords(of=None):
            return memory._titles._keywords(of or fact)

        assert keywords() == ["Lantern plan", "wharf-rota", "wick"] and keywords(plain) == ["Harbour rota", "quay"]
        assert "error" not in call(memory, action="update", fact_id=fact, keywords=["pier", "north"])
        assert keywords() == ["Lantern plan", "pier", "north"]  # the keywords it was given, after its title
        listed = {line.split("=", 1)[0]: line for line in memory.system_prompt().splitlines() if line.startswith("#")}
        assert listed[f"#{fact}"] == f"#{fact}=Lantern plan +document", listed
        assert listed[f"#{plain}"] == f"#{plain}=Harbour rota"
        assert listed[f"#{umbrella}"] == f"#{umbrella}=The red umbrella is beside the garden gate."  # its own label
        changed = call(memory, action="change", fact_id=fact, content=rota.replace("rota", "winter plan"))
        assert "error" not in changed and keywords() == ["Lantern plan"]  # the old text's keywords went, not the title
        renamed = call(memory, action="update", fact_id=fact, title="Winter lantern plan")
        assert "error" not in renamed and keywords()[0] == "Winter lantern plan"
        assert document(memory, fact)["file"] == str(file)  # a title names the fact, not its file
        assert memory._titles.listed(f"#{fact}=Winter lantern plan, Lantern plan\n#{umbrella}=umbrella…") == \
            f"#{fact}=Winter lantern plan +document\n#{umbrella}=The red umbrella"
        for args in ({"action": "search", "query": "lantern", "title": "x"},
                     {"action": "update", "fact_id": fact, "title": "x" * (titles.CHARS + 1)}):
            assert call(memory, **args).get("code") == "invalid"
        # a new fact must have a title: nothing is written without one, and the refusal says what to send
        untitled = call(memory, action="add", content="The boathouse is painted white.", origin="said")
        assert untitled.get("code") == "invalid" and "needs a title" in untitled["error"], untitled
        assert not memory.provider.store.read("SELECT 1 FROM facts WHERE content LIKE '%boathouse%'")
        titled = call(memory, action="add", content="The boathouse is painted white.", origin="said", title="Boathouse")
        assert titled["status"] == "added" and keywords(titled["fact_id"]) == ["Boathouse"]
        # a change of its text keeps that fact's title
        again = call(memory, action="change", fact_id=titled["fact_id"], content="The boathouse is painted green.",
                     origin="said")
        assert "error" not in again and keywords(titled["fact_id"])[0] == "Boathouse", again
        store = next(t for t in memory.tool_schemas() if t["name"] == "fact_store")
        assert "Required for add" in store["parameters"]["properties"]["title"]["description"]
        assert "add {content, title, origin" in call(memory, action="help", query="add")["help"]
    finally:
        memory.close()
