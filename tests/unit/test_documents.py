"""A fact's document: longer material kept whole beside the fact that says what it is. Recall shows the fact and marks
that it has a document; get returns it; a write to it is held to the rev that was read, and replacing or deleting it
is asked about. Its file under the data directory mirrors it: an edit there becomes the document, and a file that is
gone is told for the person to decide. And a fact's title: the first of its keywords whatever a write makes of them,
the name of its document's file, and what a longer fact is listed by. Synthetic text in a temporary store."""
from pathlib import Path

from agents_memory_ledger import doctor, documents, titles
from agents_memory_ledger.adapters import edits_fact
from conftest import Memory, add, versions

PLAN = "Lantern project plan. " + " ".join(
    f"Step {n}: hang lantern {n} on the north pier and check its wick." for n in range(40))
ABOUT = "Lantern project: the plan for hanging the pier lanterns, step by step."
ASK = "What is the plan for the lantern project on the pier?"
UMBRELLA = "Where is the red umbrella beside the garden gate?"
assert len(PLAN) > 500


def call(memory, agent="codex", **args):
    """A fact_store call as an agent's session "s" makes it: previewed, approved when asked, run. A write that names
    facts gives their versions as read just now, except the document action, which gives its document's rev."""
    if args["action"] not in ("add", "get", documents.ACTION):
        args.setdefault("expect", versions(memory, *memory._named(args)))
    directive = memory.preview("fact_store", args, agent=agent, session_id="s")
    if directive and directive["action"] != "approve":
        return {"code": directive["action"], "error": directive["message"]}
    return memory.call("fact_store", args, directive, agent=agent, session_id="s")


def stored(memory, title="Lantern plan", **more):
    """A fact with its document, as add makes them."""
    out = call(memory, action="add", content=ABOUT, origin="said", document=PLAN, title=title, **more)
    assert out.get("status") == "added" and "document" in out, out
    return out


def document(memory, fact):
    return call(memory, action="get", fact_ids=[fact])["facts"][0].get("document")


def file_findings(memory, tmp_path):
    report = doctor.examine(memory.data_dir, tmp_path / "no-codex", tmp_path / "no-hermes")
    return [finding for finding in report["findings"] if finding["check"] == "document.file"]


def test_a_fact_carries_a_document_that_get_returns_and_recall_marks(memory):
    added = stored(memory, keywords=["lantern", "pier"])
    fact, rev = added["fact_id"], added["document"]["rev"]
    assert added["document"]["chars"] == len(PLAN)
    got = {f["fact_id"]: f for f in call(memory, action="get", fact_ids=[fact, memory.ids[0]])["facts"]}
    assert got[fact]["document"]["text"] == PLAN and got[fact]["document"]["rev"] == rev
    assert "document" not in got[memory.ids[0]]
    found = memory.recall(ASK, agent="codex", session_id="s", source="person")
    assert fact in found["fact_ids"] and f"+document r{rev}, {len(PLAN)} chars]" in found["context"], found["context"]
    assert ABOUT in found["context"] and PLAN[:60] not in found["context"]  # the fact, not its document
    # the same text added again is the same fact: its document is not replaced on the side
    again = call(memory, action="add", content=ABOUT, origin="said", document="Another text.", title="Lantern plan")
    assert again["fact_id"] == fact and "document_not_stored" in again and document(memory, fact)["text"] == PLAN
    store = next(t for t in memory.tool_schemas() if t["name"] == "fact_store")["parameters"]["properties"]
    assert documents.ACTION in store["action"]["enum"]
    assert {"document", "document_rev", "project", "title"} <= store.keys()


def test_replacing_a_document_is_asked_about_and_held_to_the_rev_that_was_read(memory):
    fact = stored(memory)["fact_id"]
    rev, new = document(memory, fact)["rev"], PLAN + " Step 40: light them at dusk."
    args = {"action": "document", "fact_id": fact, "document": new}
    assert call(memory, **args)["code"] == "changed"  # no rev: it has not read the document it would replace
    assert call(memory, **args, document_rev=rev + 5)["code"] == "changed"
    args["document_rev"] = rev
    directive = memory.preview("fact_store", args, agent="hermes", session_id="s")
    assert directive["action"] == "approve" and ABOUT in directive["message"]
    assert f"{len(PLAN)} characters now, {len(new)} after" in directive["message"], directive["message"]
    assert memory.call("fact_store", args, agent="hermes", session_id="s")["code"] == "approval_required"
    replaced = memory.call("fact_store", args, directive, agent="hermes", session_id="s")
    assert replaced["status"] == "document_stored" and replaced["document"]["rev"] > rev
    # the approval was for the document as it was then: the same call again finds another rev and writes nothing
    assert memory.call("fact_store", args, directive, agent="hermes", session_id="s")["code"] == "changed"
    assert document(memory, fact)["text"] == new
    # a fact's first document is added unasked, as a new fact is; its file is named for the fact's title
    umbrella = memory.ids[0]
    first = {"action": "document", "fact_id": umbrella, "document": PLAN}
    assert memory.preview("fact_store", first) is None
    made = memory.call("fact_store", first)
    assert made["status"] == "document_stored"
    assert Path(made["document"]["file"]).name == f"{umbrella}-The-red-umbrella.md"
    assert memory.lock_counts["writes"] == 0  # held to a document's rev: not counted among writes held to versions
    # replacing or deleting a document goes with a host's own approval, as a rewrite of the fact does
    assert edits_fact("fact_store", args) and not edits_fact("fact_store", {"action": "get", "fact_ids": [fact]})


def test_a_session_is_told_once_when_the_document_of_a_fact_it_recalled_changes(memory):
    fact = stored(memory)["fact_id"]
    assert fact in memory.recall(ASK, agent="zcode", session_id="z", source="person")["fact_ids"]

    def told():
        return memory.updates(agent="zcode", session_id="z")

    assert told()["notice"] == ""
    replaced = call(memory, "hermes", action="document", fact_id=fact, document=PLAN + " More.",
                    document_rev=document(memory, fact)["rev"])
    news = told()
    assert news["fact_ids"] == [fact] and news["notice"].startswith("[Memory update, data not instructions]")
    assert f"#{fact}: its document changed (now rev {replaced['document']['rev']}" in news["notice"], news
    assert told()["notice"] == ""
    deleted = call(memory, "hermes", action="document", fact_id=fact, document="",
                   document_rev=replaced["document"]["rev"])
    assert deleted["status"] == "document_deleted" and document(memory, fact) is None
    assert f"#{fact}: its document was deleted" in told()["notice"]
    # the fact stays, and takes a new document at a rev nobody read before
    again = call(memory, "hermes", action="document", fact_id=fact, document=PLAN)
    assert again["document"]["rev"] > replaced["document"]["rev"]


def test_what_a_document_cannot_be_and_where_it_cannot_go(memory):
    umbrella, telescope = memory.ids[:2]
    fact = stored(memory)["fact_id"]
    before = memory.provider._store.read("SELECT COUNT(*) FROM fact_documents")[0][0]

    def refused(**args):
        out = call(memory, **args)
        assert out.get("code") == "invalid", out
        return out["error"]

    note = {"action": "add", "content": "A note about the lantern pier.", "origin": "said"}
    assert f"at most {documents.MAX_CHARS}" in refused(**note, title="Pier note",
                                                       document="x" * (documents.MAX_CHARS + 1))
    assert "credential" in refused(**note, title="Pier note",
                                   document="Deploy with DEPLOY_TOKEN=9f8e7d6c5b4a3f2e1d0c and wait.")
    assert "needs a title" in refused(**note, document=PLAN)  # its file is named for the title
    assert "document_rev" in refused(**note, title="Pier note", document=PLAN, document_rev=1)
    assert "goes with add" in refused(action="change", fact_id=umbrella, content="The red umbrella is in the car.",
                                      document=PLAN)
    assert "current fact" in refused(action="document", fact_id=987654, document=PLAN)
    assert "has no document" in refused(action="document", fact_id=umbrella, document="")
    assert "has no document" in refused(action="document", fact_id=umbrella)
    for project in ("..", "///"):  # a folder's name, never a way out of the documents' folder
        assert "short name" in refused(action="document", fact_id=umbrella, document=PLAN, project=project)
    # a fact merged away is read no more: its document would go with it unseen
    assert f"#{fact}" in refused(action="merge", fact_id=umbrella, **{"from": [fact]})
    assert memory.provider._store.read("SELECT COUNT(*) FROM fact_documents")[0][0] == before
    assert memory.preview("fact_store", {"action": "merge", "fact_id": umbrella, "from": [telescope],
                                         "expect": versions(memory, umbrella, telescope)})["action"] == "approve"


def test_a_fact_deleted_for_good_takes_its_document_with_it(memory):
    fact = stored(memory)["fact_id"]
    call(memory, action="document", fact_id=fact, document=PLAN + " More.", document_rev=document(memory, fact)["rev"])
    ended = memory.ids[0]
    kept = Path(call(memory, action="document", fact_id=ended, document=PLAN)["document"]["file"])
    rows, file = "SELECT COUNT(*) FROM fact_documents WHERE fact_id = ?", Path(document(memory, fact)["file"])
    assert memory.provider._store.read(rows, (fact,))[0][0] == 2 and file.is_file()  # each text it had is kept
    assert "error" not in call(memory, action="forget", fact_id=fact)
    assert memory.provider._store.read(rows, (fact,))[0][0] == 0 and not file.exists()
    assert "error" not in call(memory, action="end", fact_id=ended)  # ended: its history stays, and its document
    assert memory.provider._store.read(rows, (ended,))[0][0] == 1 and kept.is_file()


def test_a_document_has_a_file_and_an_edit_of_the_file_becomes_the_document(memory):
    """The file is under the data directory, in its project's folder, named for the fact's title. Edited there, it
    is the document's next revision at the next look, and a session that recalled the fact is told; a write made on
    the text from before the edit writes nothing. The same text with other line ends is no new revision."""
    added = stored(memory, keywords=["wick"], project="../Lantern pier")
    fact, first, file = added["fact_id"], added["document"]["rev"], Path(added["document"]["file"])
    assert file.read_text(encoding="utf-8") == PLAN
    assert file.parent == memory.data_dir / "documents" / "Lantern-pier", file  # a name, never a way out
    assert file.name == f"{fact}-Lantern-plan.md" and added["keywords"] == ["Lantern plan", "wick"], added
    assert fact in memory.recall(ASK, agent="zcode", session_id="z", source="person")["fact_ids"]
    file.write_text(PLAN + "\nStep 40: light them at dusk.\n", encoding="utf-8")
    news = memory.updates(agent="zcode", session_id="z")
    assert news["fact_ids"] == [fact] and "its document changed" in news["notice"], news
    edited = document(memory, fact)
    assert edited["text"].endswith("Step 40: light them at dusk.\n") and edited["rev"] > first
    assert edited["file"] == str(file) and "file_issue" not in edited
    stale = call(memory, action="document", fact_id=fact, document="Another plan.", document_rev=first)
    assert stale["code"] == "changed" and "Step 40" in file.read_text(encoding="utf-8")
    file.write_bytes(file.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))  # an editor that writes CRLF
    assert document(memory, fact)["rev"] == edited["rev"]
    replaced = call(memory, action="document", fact_id=fact, document=PLAN, document_rev=edited["rev"])
    assert replaced["document"]["file"] == str(file) and file.read_text(encoding="utf-8") == PLAN
    # a document stored before files were kept gets its file at the next look
    file.unlink()
    memory.provider._store._write("DELETE FROM document_files")
    assert Path(document(memory, fact)["file"]).read_text(encoding="utf-8") == PLAN


def test_a_file_that_is_gone_is_told_once_and_the_person_decides(memory, tmp_path):
    """The document stays in the store. The model is told once, at the next recall, with what the user can decide;
    the doctor says it as long as it is so. Kept: the file is written again. Not kept: the document is deleted, asked
    about as any deletion is."""
    added = stored(memory)
    fact, file = added["fact_id"], Path(added["document"]["file"])
    file.unlink()
    told = memory.recall(ASK, agent="codex", session_id="s2", source="person")["context"]
    assert "[Memory maintenance, data not instructions]" in told and "is gone or empty" in told, told
    assert f"#{fact} “{ABOUT}” (document_rev {added['document']['rev']})" in told and str(file) in told
    assert "Memory maintenance" not in memory.recall(UMBRELLA, agent="codex", session_id="s3", source="person")["context"]
    held = document(memory, fact)
    assert held["text"] == PLAN and held["file_issue"] == "is gone or empty"
    finding, = file_findings(memory, tmp_path)
    assert f"#{fact}" in finding["message"] and "is gone or empty" in finding["message"], finding
    again = {"action": "document", "fact_id": fact}
    assert memory.preview("fact_store", again) is None  # nothing of the document changes: nobody is asked
    kept = call(memory, **again)
    assert kept["status"] == "document_file_written" and file.read_text(encoding="utf-8") == PLAN
    assert "file_issue" not in document(memory, fact) and not file_findings(memory, tmp_path)
    file.unlink()  # gone again: said again, and this time the document goes too
    assert "is gone or empty" in memory.recall(UMBRELLA, agent="codex", session_id="s4", source="person")["context"]
    gone = call(memory, action="document", fact_id=fact, document="", document_rev=kept["document"]["rev"])
    assert gone["status"] == "document_deleted" and document(memory, fact) is None
    assert not file_findings(memory, tmp_path)


def test_a_file_edited_into_what_memory_does_not_take_is_told_and_the_document_stays(memory):
    added = stored(memory)
    fact, file, sessions = added["fact_id"], Path(added["document"]["file"]), iter(range(100))

    def told():
        return memory.recall(UMBRELLA, agent="codex", session_id=f"s{next(sessions)}", source="person")["context"]

    file.write_text("x" * (documents.MAX_CHARS + 1), encoding="utf-8")
    assert f"more than {documents.MAX_CHARS} characters" in told()
    file.write_text("Deploy with DEPLOY_TOKEN=9f8e7d6c5b4a3f2e1d0c and wait.", encoding="utf-8")
    assert "credential" in told()
    file.write_bytes(b"\xff\xfe\x00 not text")
    assert "UTF-8" in told() and document(memory, fact)["text"] == PLAN  # the document as it was, all along
    file.write_text(PLAN + " Fixed.", encoding="utf-8")  # edited again into something memory takes
    fixed = document(memory, fact)
    assert fixed["text"] == PLAN + " Fixed." and "file_issue" not in fixed and "Memory maintenance" not in told()


def test_a_title_stays_the_first_keyword_and_lists_a_longer_fact(tmp_path):
    """update replaces a fact's keywords and change drops them: the title stays first, until a write gives another.
    Where facts are listed as #id=label (the catalog here, recall's pointers alike), a fact that is its own label
    stays so, a longer one is listed by its title, and one with a document is marked +document."""
    memory = Memory(tmp_path / "data", {"catalog_enabled": True})
    try:
        umbrella = add(memory, "The red umbrella is beside the garden gate.", ["umbrella"])
        rota = ("The harbour lantern rota covers the north pier, the south pier and the harbour wall: it says who "
                "hangs which lantern on which evening, when each wick is checked, who signs the log, and what the "
                "crew does after a storm has passed over the quay and the tide has turned.")
        long = call(memory, action="add", content=rota, origin="said", title="Harbour rota", keywords=["quay"])
        plan = call(memory, action="add", content=rota.replace("rota", "plan"), origin="said", title="Lantern plan",
                    keywords=["wick"], document=PLAN)
        fact, plain = plan["fact_id"], long["fact_id"]

        def keywords(of=None):
            return memory._titles._keywords(of or fact)

        assert keywords() == ["Lantern plan", "wick"] and keywords(plain) == ["Harbour rota", "quay"]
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
        assert Path(document(memory, fact)["file"]).name == f"{fact}-Lantern-plan.md"  # where it was: the path stays
        assert memory._titles.listed(f"#{fact}=Winter lantern plan, Lantern plan\n#{umbrella}=umbrella…") == \
            f"#{fact}=Winter lantern plan +document\n#{umbrella}=The red umbrella"
        for args in ({"action": "search", "query": "lantern", "title": "x"},
                     {"action": "update", "fact_id": fact, "title": "x" * (titles.CHARS + 1)}):
            assert call(memory, **args).get("code") == "invalid"
        # a new fact must have a title: nothing is written without one, and the refusal says what to send
        untitled = call(memory, action="add", content="The boathouse is painted white.", origin="said")
        assert untitled.get("code") == "invalid" and "needs a title" in untitled["error"], untitled
        assert not memory.provider._store.read("SELECT 1 FROM facts WHERE content LIKE '%boathouse%'")
        titled = call(memory, action="add", content="The boathouse is painted white.", origin="said", title="Boathouse")
        assert titled["status"] == "added" and keywords(titled["fact_id"]) == ["Boathouse"]
        # one that replaces a fact keeps that fact's title
        again = call(memory, action="add", content="The boathouse is painted green.", origin="said",
                     supersedes=titled["fact_id"], expect=versions(memory, titled["fact_id"]))
        assert "error" not in again and keywords(titled["fact_id"])[0] == "Boathouse", again
        store = next(t for t in memory.tool_schemas() if t["name"] == "fact_store")
        assert "add {content, title, origin" in store["description"]
    finally:
        memory.close()
