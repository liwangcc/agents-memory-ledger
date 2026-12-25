"""What the daily review lists: each item checked against the store and the user's own words, laid out the same way
whatever the model, and picked from with a few words to any agent. Synthetic facts in a temporary store."""
import datetime
import json
import os

import pytest

from agents_memory_ledger import listing, tidy
from agents_memory_ledger.daily import _JOB

SAID = "以后提交说明一律用英文，别写中文。\nThe umbrella is in the shed now, not at the gate"
ANSWER = """Here is the list.
[Ledger list]
item: add
title: 雨伞放哪
text: 红伞放在棚子里。
keywords: 雨伞, 棚子，出门带伞
said: codex, 12-23 10:00 | The umbrella is in the shed now … not at the gate

**item**: standing
title: 提交说明的语言
text: 提交说明一律用英文。
said: codex, 12-23 10:01 | “以后提交说明一律用英文”

item: merge {0} {1}
title: 杉木柜里的东西
text: The red umbrella and the copper telescope
  are both in the cedar cabinet.
why: 两条说的是同一个柜子。

item: split {2}
title: 例会时间
text: 周五的例会下午三点开。
keywords: 例会, 几点开会
title: 例会地点
text: 例会在二楼会议室。
keywords: 例会, 二楼, 去哪开会
why: 时间和地点会分开问。
"""


def show(memory, answer, *ids, words=SAID):
    return listing.show(memory, answer.format(*(ids or memory.ids)), words)


def store(memory, message, agent="codex"):
    """The user's reply as an agent passes it on: what the person is asked, and the answer."""
    call = {"action": "picked", "query": message}
    assert memory.call("fact_store", call, agent=agent)["code"] == "approval_required"  # never unasked
    asked = memory.preview("fact_store", call, agent=agent)
    return asked["message"], memory.call("fact_store", call, asked, agent=agent)


def kept(memory):
    return json.loads(max((memory.data_dir / "reviews").glob("*.json")).read_text(encoding="utf-8"))["items"]


def test_the_items_are_checked_numbered_and_laid_out_with_a_page(memory):
    out = show(memory, ANSWER)
    assert out["items"] == 4 and out["thrown"] == []
    assert [item["op"] for item in kept(memory)] == ["add", "standing", "split", "merge"]  # by what is done
    text = out["chat"]
    assert "关键词：雨伞、棚子、出门带伞" in text and "＋ **新增**\n\n**1. 雨伞放哪**  \n" in text and "用户说的：“以后提交说明一律用英文” — Codex, 12-23 10:01  \n记下：" in text
    assert "⇶ **拆分**\n\n**3. " in text and "** 1→2  \n" in text and "⇉ **合并**\n\n**4. 杉木柜里的东西** 2→1  \n" in text
    assert out["page"] in text and "两条说的是同一个柜子" in text and "存 1 3" in text
    assert "cedar cabinet" not in text  # a changed fact is a line in the chat, its text is on the page
    assert out["page"] not in out["attached"]
    page = open(out["page"], encoding="utf-8").read()
    assert "@@" not in page and "http" not in page.replace("http-equiv", "")  # nothing left out, nothing loaded
    assert "<del>is beside</del> the <del>garden gate</del>." in page and page.count('aria-pressed="false"') == page.count("<section ") == 4
    assert "are both in the cedar cabinet." in page and '<strong>例会时间</strong><span data-part="1">周五的例会下午三点开。</span><ul>' in page
    assert page.index("改到下午三点，在二楼会议室。") < page.index("周五的例会下午三点开。") < page.index("<strong>例会地点")
    assert [page.count(f'<i class="{at}"') for at in ("alone", "in first", "in", "to", "from", "out", "out last")] == [
        2, 1, 1, 1, 1, 1, 1]  # two added, two gathered into one, one parted into two


def test_an_end_and_a_duplicate_are_drawn_as_such(memory):
    from conftest import add

    text = memory.facts()[1]["content"]
    again = add(memory, "In the cedar cabinet there is a telescope of copper.", ["telescope"])
    out = show(memory, "[Ledger list]\nitem: end {0}\nwhy: it is over\nitem: merge {1} " + str(again) + "\ntext: " + text + "\nwhy: twice")
    page = open(out["page"], encoding="utf-8").read()
    assert "<s>The red umbrella is beside the garden gate.</s>" in page and "~~The red umbrella" in out["chat"]
    assert "Duplicates 2→1" in page and "－ **Remove**" in out["chat"] and "＝ **Duplicates**" in out["chat"]
    assert store(memory, "store all")[1] == {"status": "picked", "done": [1, 2]}
    left = {fact["fact_id"]: fact for fact in memory.facts()}
    assert set(left) == {memory.ids[1], memory.ids[2]} and left[memory.ids[1]]["content"] == text
    assert left[memory.ids[1]]["keywords"] == ["telescope"]


def test_a_list_is_grouped_by_what_is_done(memory):
    from conftest import add

    def fact(text):
        return add(memory, text, ["k"])

    same, again = fact("The blue kettle is on the stove."), fact("On the stove there is a blue kettle.")
    late = fact("The dentist is on Friday at nine.")
    # as a model gives them: mixed, a merge between a duplicate and a split, and what was said after what was not
    out = show(memory, "[Ledger list]\n"
               f"item: merge {same} {again}\ntext: The blue kettle is on the stove.\nwhy: twice\n"
               "item: split {2}\ntitle: a\ntext: 周五的例会下午三点开。\nkeywords: k\ntitle: b\ntext: 例会在二楼会议室。\nkeywords: k\nwhy: two\n"
               "item: merge {0} {1}\ntext: The red umbrella and the copper telescope are in the cabinet.\nwhy: one place\n"
               f"item: end {late}\nwhy: it is over\n"
               "item: standing\ntext: 提交说明一律用英文。\nsaid: codex | 以后提交说明一律用英文\n"
               "item: add\ntitle: Shed\ntext: The umbrella is in the shed.\nkeywords: k\nsaid: codex | The umbrella is in the shed now")
    assert out["thrown"] == [] and [(item["n"], item["op"]) for item in kept(memory)] == [
        (1, "add"), (2, "standing"), (3, "end"), (4, "split"), (5, "merge"), (6, "merge")]
    names = ["新增", "新增到常驻记忆", "删除", "拆分", "合并", "去重"]
    page = open(out["page"], encoding="utf-8").read()
    for text, heading in ((out["chat"], " **{}**\n"), (page[page.index("<nav>"):], "<p>{}</p>")):
        places = [text.index(heading.format(name)) for name in names]
        assert places == sorted(places)
    assert kept(memory)[5]["ids"] == [same, again] and page.count(f'd="{listing._ICON["same"]}"') == 2  # its tab, its heading
    assert "**更新**" not in out["chat"] and "<p>更新</p>" not in page  # a kind with nothing in it is not named


def test_what_the_user_said_comes_first_in_its_kind(memory):
    show(memory, "[Ledger list]\nitem: rewrite {1}\ntext: The copper telescope is in the cabinet.\nwhy: shorter\n"
                 "item: rewrite {0}\ntext: The red umbrella is in the shed.\nsaid: codex | The umbrella is in the shed now")
    assert [item["ids"] for item in kept(memory)] == [[memory.ids[0]], [memory.ids[1]]]


def test_only_what_a_reader_would_miss_is_marked():
    def marked(text, *others):
        return listing._marked([text], list(others), "del")[0]

    assert marked("备份每天跑，保留 14 天。", "保留 14 天，备份每天跑。") == "备份每天跑，保留 14 天。"  # moved, not gone
    assert marked("博客部署在 Netlify。", "博客托管在 Netlify。") == "博客部署在 Netlify。"  # put another way
    assert marked("四块硬盘，做 RAID 5。", "四块硬盘。") == "四块硬盘，<del>做 RAID 5</del>。"
    assert marked("a <b> & 端口 8081", "端口") == "<del>a &lt;b&gt; &amp; 端口 8081</del>"  # a fact's text is text


def test_a_short_list_needs_no_page_and_speaks_the_users_language(memory):
    out = show(memory, "[Ledger list]\nitem: add\ntitle: Umbrella\ntext: The umbrella is in the shed.\n"
                       "keywords: umbrella, rain\nsaid: codex, 12-23 | The umbrella is in the shed now")
    assert out["page"] == "" and "＋ **New**" in out["chat"] and "store 1 3" in out["chat"]
    assert show(memory, "[SILENT]")["chat"] == listing.SILENT and show(memory, "Nothing today.")["chat"] == ""


@pytest.mark.parametrize("item, reason", [
    ("add\ntitle: x\ntext: The umbrella is blue.\nsaid: codex | the umbrella is blue", "no message"),
    ("add\ntext: The umbrella is in the shed.\nsaid: codex | The umbrella is in the shed now", "without a title"),
    ("add\ntitle: x\ntext: The umbrella is in the shed.", "no message"),
    ("rewrite 999\ntext: x\nwhy: y", "not there"), ("merge {0}\ntext: x\nwhy: y", "number of facts"),
    ("split {0}\ntitle: a\ntext: x\nwhy: y", "number of texts"), ("end {0}", "no reason"),
    ("rewrite {0}\ntext: the red umbrella is beside the garden gate\nwhy: y", "nothing changes"),
    ("rewrite {0}\ntext: " + "x" * 501 + "\nwhy: y", "too long"), ("standing\ntext: " + "x" * 201 + "\nsaid: a | "
     "The umbrella is in the shed now", "too long"), ("erase {0}\nwhy: y", "no such kind"),
    ("add\ntitle: x\ntext: The umbrella is in the shed.\nsaid: codex | The umbrella is in the shed now", "without keywords"),
    ("merge {0} {1}\ntitle: x\ntext: 写时间一律用北京时间。\nkeywords: 时间\nwhy: a wrong number", "nothing to do with"),
    ("rewrite {2}\ntext: The kettle is on the shelf.\nwhy: a wrong number", "nothing to do with"),
    ("rewrite {0}\ntext: DEPLOY_TOKEN=9f8e7d6c5b4a3f2e1d0c\nwhy: y", "")])
def test_an_item_that_is_not_right_is_thrown_away(memory, item, reason):
    out = show(memory, "[Ledger list]\nitem: " + item)
    assert out["chat"] == listing.SILENT and len(out["thrown"]) == 1 and reason in out["thrown"][0]
    assert not list((memory.data_dir / "reviews").glob("*")) if (memory.data_dir / "reviews").exists() else True


def test_the_user_sees_all_that_is_stored_and_that_is_what_is_stored(memory, tmp_path):
    """The title, the keywords and whether a document stays: a change without keywords would drop the old ones, and a
    fact that points to a document cannot be merged away."""
    umbrella, telescope, meeting = memory.ids
    notes = tmp_path / "notes.md"
    notes.write_text("x", encoding="utf-8")
    revs = {str(fact["fact_id"]): fact["rev"] for fact in memory.facts()}
    memory.call("fact_store", {"action": "update", "fact_id": telescope, "file": str(notes),
                               "expect": {str(telescope): revs[str(telescope)]}})
    out = show(memory, "[Ledger list]\nitem: merge {0} {1}\ntitle: Garden things\ntext: The umbrella and the telescope "
                       "are in the shed.\nkeywords: umbrella, astronomy\nwhy: one place\n"
                       "item: rewrite {2}\ntext: 例会改到周四。\nwhy: moved")
    rewrite, merge = kept(memory)
    assert merge["ids"] == [telescope, umbrella]  # the one with the document is kept
    assert merge["new"][0]["keywords"] == ["notes", "umbrella", "astronomy"]  # and its name goes on finding it
    assert rewrite["new"][0]["keywords"] == ["例会"] and rewrite["new"][0]["title"]  # none given: as they were
    page = open(out["page"], encoding="utf-8").read()
    assert "<li><del>telescope</del></li>" in page and "<li>umbrella</li>" in page and "<strong>Garden things</strong>" in page
    assert page.count("附件没有改动</small>") == 1 and page.count("存入 · 没有附件</small>") == 2
    assert out["chat"].count("附件：没有改动") == 1
    asked, done = store(memory, "store all")
    assert done == {"status": "picked", "done": [1, 2]}
    assert asked.count("Merge 2→1") == 1 and f"Update #{meeting}" in asked and "2 in all" in asked  # one question
    fact = next(fact for fact in memory.facts() if fact["fact_id"] == telescope)
    assert [fact["title"], *fact["keywords"]] == ["Garden things", "notes", "umbrella", "astronomy"]
    assert fact["document"] == str(notes)


def test_two_documents_are_not_merged(memory, tmp_path):
    for fact in memory.facts()[:2]:
        path = tmp_path / f"{fact['fact_id']}.md"
        path.write_text("x", encoding="utf-8")
        memory.call("fact_store", {"action": "update", "fact_id": fact["fact_id"], "file": str(path),
                                   "expect": {str(fact["fact_id"]): fact["rev"]}})
    out = show(memory, "[Ledger list]\nitem: merge {0} {1}\ntext: x y z\nkeywords: k\nwhy: w")
    assert out["items"] == 0 and "two documents" in out["thrown"][0]


def test_one_fact_is_in_one_item_and_a_list_has_an_end(memory):
    twice = show(memory, "[Ledger list]\nitem: end {0}\nwhy: a\nitem: rewrite {0}\ntext: x y z\nwhy: b")
    assert twice["items"] == 1 and "another item changes" in twice["thrown"][0]
    many = "".join(f"item: add\ntitle: t{n}\ntext: Fact number {n} is here.\nkeywords: k\nsaid: codex | umbrella is in the shed\n" for n in range(7))
    assert show(memory, "[Ledger list]\n" + many)["items"] == listing.FROM_TALKS


@pytest.mark.parametrize("message, numbers", [
    ("存 1 3", [1, 3]), ("存1、3。", [1, 3]), ("记下第2条", [2]), ("都存", [1, 2, 3, 4]), ("都存，除了 4", [1, 2, 3]),
    ("除了2和3，其他都存", [1, 4]), ("store 1, 3 and 4", [1, 3, 4]), ("Keep all but 2", [1, 3, 4]), ("save all", [1, 2, 3, 4])])
def test_a_few_words_to_any_agent_pick_from_the_list(memory, message, numbers):
    show(memory, ANSWER)
    told = memory.recall(message, agent="codex", session_id="elsewhere", source="person")["block"]
    call = json.loads(told[told.index('{"action"'):told.index("} Then") + 1])
    assert "[Ledger list of " in told and call == {"action": "picked", "query": message}
    assert [item["n"] for item in listing.read(memory.data_dir, message).items] == numbers
    assert len(listing.left(memory.data_dir)) == 4  # told is not stored
    assert store(memory, call["query"])[1]["done"] == numbers
    assert len(listing.left(memory.data_dir)) == 4 - len(numbers)  # what was not taken is not listed again


def test_one_question_and_the_store_says_what_the_page_said(memory):
    show(memory, ANSWER)
    asked, done = store(memory, "都存")
    assert done["done"] == [1, 2, 3, 4] and "not_done" not in done
    assert "4 in all" in asked and "once" in asked and "提交说明一律用英文。" in asked
    texts = {fact["title"]: (fact["content"], fact["keywords"]) for fact in memory.facts()}
    assert texts == {"雨伞放哪": ("红伞放在棚子里。", ["雨伞", "棚子", "出门带伞"]),
                     "杉木柜里的东西": ("The red umbrella and the copper telescope are both in the cedar cabinet.",
                                 ["umbrella", "telescope"]),
                     "例会时间": ("周五的例会下午三点开。", ["例会", "几点开会"]),
                     "例会地点": ("例会在二楼会议室。", ["例会", "二楼", "去哪开会"])}
    assert memory.standing()["text"] == "提交说明一律用英文。"


def test_the_users_own_wording_is_what_is_stored(memory):
    show(memory, ANSWER)
    asked, done = store(memory, "存 1、3（Ledger " + datetime.date.today().isoformat()[5:] + " 的清单）\n"
                                "1 改成： 红伞放在后院的棚子里。\n3-2 改成：例会在三楼。")
    assert done["done"] == [1, 3] and "后院" in asked and "三楼" in asked
    assert {"红伞放在后院的棚子里。", "例会在三楼。", "周五的例会下午三点开。"} <= {fact["content"] for fact in memory.facts()}
    long = memory.preview("fact_store", {"action": "picked", "query": "存 2\n2 改成：" + "长" * 201})
    assert long["action"] == "block" and "at most 200" in long["message"]
    secret = memory.preview("fact_store", {"action": "picked", "query": "存 1\n1 改成：DEPLOY_TOKEN=9f8e7d6c5b4a3f2e1d0c"})
    assert secret["action"] == "block" and "9f8e" not in secret["message"]
    assert "afterwards" in listing.picked(memory.data_dir, "存 1\n顺便把 README 改了")


def test_a_fact_changed_since_stops_its_own_item_alone_and_whole(memory, monkeypatch):
    umbrella, telescope, meeting = memory.ids
    show(memory, ANSWER)
    fact = memory.facts()[0]
    change = {"action": "change", "fact_id": umbrella, "content": "The red umbrella is lost.", "expect": {str(umbrella): fact["rev"]}}
    memory.call("fact_store", change, memory.preview("fact_store", change))
    asked, done = store(memory, "store 1, 3 and 4")
    assert "(Not 4: those facts changed" in asked and "2 in all" in asked
    assert done["done"] == [1, 3] and [one["item"] for one in done["not_done"]] == [4]
    assert "The red umbrella is lost." in {one["content"] for one in memory.facts()}

    # half of an item is never left: the second call of a split fails, and the first is undone with it
    show(memory, "[Ledger list]\nitem: split {1}\ntitle: a\ntext: The telescope is copper.\nkeywords: k\ntitle: b\n"
                 "text: The telescope is in the cabinet.\nkeywords: k\nwhy: w")
    run = memory._run

    def fails(name, args, *rest):
        return {"error": "no", "code": "blocked"} if args.get("title") == "b" else run(name, args, *rest)

    monkeypatch.setattr(memory, "_run", fails)
    assert store(memory, "store 1")[1]["not_done"] == [{"item": 1, "why": "no"}]
    monkeypatch.undo()
    assert next(one for one in memory.facts() if one["fact_id"] == telescope)["content"] == (
        "The copper telescope is in the cedar cabinet.")
    assert store(memory, "store 1")[1]["done"] == [1]


def test_only_a_reply_to_a_list_runs(memory):
    for query in ("store 1", "hello", None):
        asked = memory.preview("fact_store", {"action": "picked", **({"query": query} if query else {})})
        assert asked["action"] == "block" and "picks nothing" in asked["message"]
    show(memory, ANSWER)
    call = {"action": "picked", "query": "store 1"}
    other = memory.preview("fact_store", {"action": "picked", "query": "store 2"})
    assert memory.call("fact_store", call, other)["code"] == "changed"  # approved is what was shown, not another pick


def test_other_messages_and_old_lists_pick_nothing(memory):
    assert listing.picked(memory.data_dir, "存 1 3") == ""  # there is no list
    show(memory, ANSWER)
    for message in ("存 1 个文件到桌面", "都存了吗", "记得 3 点开会", "store the 3 files", "1 3"):
        assert listing.picked(memory.data_dir, message) == "", message
    assert "picked nothing" in listing.picked(memory.data_dir, "都不存")
    path = next((memory.data_dir / "reviews").glob("*.json"))
    old = datetime.date.today() - datetime.timedelta(days=10)
    path.rename(path.with_name(f"{old.isoformat()}.json"))
    assert listing.picked(memory.data_dir, "存 1") == ""
    assert '"action": "picked"' in listing.picked(memory.data_dir, f"存 1（Ledger {old.isoformat()[5:]} 的清单）")  # as the page copies it
    path.with_name(f"{old.isoformat()}.json").rename(path.with_name("2020-01-01.json"))
    assert listing.left(memory.data_dir) == [] and not list((memory.data_dir / "reviews").glob("2020*"))


def test_the_facts_come_with_what_this_machine_can_tell(memory, monkeypatch, tmp_path):
    from conftest import add

    monkeypatch.setattr(tidy, "_PASSING", set())  # the test's own files are under /tmp on Linux
    here, gone = tmp_path / "notes.md", tmp_path / "gone.md"
    here.write_text("x", encoding="utf-8")
    both = add(memory, f"The notes are {here} and the plan is {gone}。")
    found = {fact["fact_id"]: fact for fact in tidy.digest(memory)["facts"]}
    assert set(found) == {*memory.ids, both} and found[both]["signs"] == [f"not on this computer: {gone}"]
    assert found[memory.ids[0]]["title"] and "signs" not in found[memory.ids[0]]
    monkeypatch.setattr(tidy, "MOST", 150)  # a large store: the ones with a sign first, the others in turns
    turns = [{fact["fact_id"] for fact in tidy.digest(memory, week)["facts"]} for week in range(4)]
    assert all(both in turn or len(found[both]["content"]) > 150 for turn in turns)
    assert tidy.digest(memory, 0)["facts_left_for_later"] > 0


def test_a_path_is_missing_only_where_every_way_to_read_it_is(tmp_path, monkeypatch):
    monkeypatch.setattr(tidy, "_PASSING", tidy._PASSING - {"tmp"})  # where these are, on Linux
    here = tmp_path.as_posix()
    for name in ("with a space", "资料", "Kevin's notes", "repo"):
        (tmp_path / name).mkdir()
    for name in ("notes.md", "计划.md", "with a space/a.md", "report(1).pdf", "报告（终稿）.docx", "三体《黑暗森林》.txt", "甲，乙.md", "a,b.csv", "Kevin's notes/a.md", "资料/周报"):
        (tmp_path / name).write_text("x", encoding="utf-8")
    for there in ("see {}/notes.md.", "{}/notes.md, then", "{}/notes.md:42 has it", "{}/notes.md:42-50", "{}/notes.md#L3", "看{}/notes.md里写的", "在{}下面",
                  "{}/计划.md里的 TODO", "“{}/计划.md”", "docker run -v {}/notes.md:/etc/none/notes.md", "{}/with a space/a.md", "{}/*.md", "{}/none*.md",
                  "{}/<name>/x.md", "{}/{{a,b}}.md", "{}/.../x.md", "{}/report(1).pdf", "{}/报告（终稿）.docx", "{}/三体《黑暗森林》.txt", "{}/甲，乙.md", "{}/a,b.csv",
                  "{}/Kevin's notes/a.md", "在{}/资料里", "{}/资料/周报里面", "{}/notes.md#install", "{}/notes.md:ro", "{}/notes.md:L12", "{}/notes.md::test_x",
                  "{}/notes.md:12:import", "cd {}/repo&& make", "{}/none/YYYY-MM-DD.md".replace("none/", ""), "{}/XXX.md", "{}/NOTES.md里",
                  "{}/notes", "{}/计划", "{}/notes.md.然后", "{}/notes.md--旧版", "{}/notes.md_旧", "{}/MM-DD.md", "{}/v-X.Y.Z.zip"):
        assert tidy.missing(there.format(here)) == [], there
    for gone, named in (("看{}/none.md 吧", "{}/none.md"), ("{}/none.md:42.", "{}/none.md"), ("{0}/none.md, {0}/none.md", "{}/none.md"),
                        ("{}/none/*.md", "{}/none/"), ("{}/没有.md。", "{}/没有.md"), ("--out={}/none/a.md", "{}/none/a.md"),
                        ("{}/notes.md.bak", "{}/notes.md.bak"), ("{}/notes-old/a.md", "{}/notes-old/a.md"), ("{}/repo2/a.md", "{}/repo2/a.md")):
        assert tidy.missing(gone.format(here)) == [named.format(here)], gone
    for other in ("C:\\", "C:\\.", "C:\\…", "~/…", "/.../x", "C:/\0x", "~/" + "x" * 5000, "Q:/none/x"):
        assert tidy.missing(f"at {other} or so") == [], other


NO_PATHS = ("/compact 以后", "POST /v1/recall", "see https://example.org/home/me/x and file:///home/me/x", "host:/home/me/x", "and/or/both", "$HOME/none/x",
            "../home/none/x", "2026/12/24", "/dev/none/x and /proc/99999999/x", "/no-such-root/x", "/mnt/no-such-disk/x", "/Volumes/No-such-disk/x",
            "GET /home/feed", "/home/nobody-here/app/a.md", "/Users/nobody-here/a.md", "/tmp/none.log")


@pytest.mark.skipif(os.name != "posix", reason="paths from the root")
def test_a_path_from_the_root_or_from_home_is_looked_at(tmp_path, monkeypatch):
    with monkeypatch.context() as patch:
        patch.setenv("HOME", str(tmp_path))
        patch.setattr(tidy, "_PASSING", tidy._PASSING - {"tmp"})  # where this home is
        assert tidy.missing("~/.notes and ~/.none") == ["~/.notes", "~/.none"]
        (tmp_path / ".notes").write_text("x", encoding="utf-8")
        assert tidy.missing("~/.notes, ~/.none") == ["~/.none"]
    assert tidy.missing("/usr/nobody-here/a.md; /etc/nobody-here") == ["/usr/nobody-here/a.md", "/etc/nobody-here"]
    for text in NO_PATHS:
        assert tidy.missing(text) == [], text

    def closed(path):
        raise PermissionError(path)
    with monkeypatch.context() as patch:  # a directory of another account's: not to be seen is not gone
        patch.setattr(tidy.os, "stat", closed)
        assert tidy.missing("/usr/x/a.md") == []
    with monkeypatch.context() as patch:  # WSL, with one of its drives there
        seen = []
        patch.setattr(tidy.os.path, "isdir", lambda path: path == "/mnt/c")
        patch.setattr(tidy, "_gone", lambda path: seen.append(path))
        assert tidy.missing("C:\\work\\a.md and D:\\work\\a.md") == [] and seen == ["/mnt/c/work/a.md"]


@pytest.mark.skipif(os.name != "nt", reason="what Windows cannot look at")
def test_on_windows_nothing_is_said_of_another_systems_path():
    for text in (*NO_PATHS, "~/none/x", "/home/none/x"):
        assert tidy.missing(text) == [], text


def test_the_form_the_review_is_told_is_the_form_that_is_read():
    form = _JOB[_JOB.index("[Ledger list]"):].replace("{deliver}", "")
    items = listing.parse(form)
    assert [item["op"] for item in items] == ["add", "standing", "rewrite", "merge", "split", "end"]
    assert set(listing._IDS) == {item["op"] for item in items}
    assert all(listing._IDS[item["op"]][0] <= len(item["ids"]) <= listing._IDS[item["op"]][1] for item in items)
    assert len(items[4]["new"]) == 2 and all(part["keywords"] for item in items for part in item["new"] if item["op"] != "standing")
