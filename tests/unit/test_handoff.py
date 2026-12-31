"""The handoff box: who may start what, one window for each agent, what comes back, and above all when things go: never
while somebody works on them or has not taken the answers, and never not at all. Made-up work, a clock of the test's own."""
import json
import os
import re
import threading
import xml.etree.ElementTree as ET

import pytest

from agents_memory_ledger import __main__, handoff, handoff_face
from agents_memory_ledger import config as settings
from agents_memory_ledger.handoff import DAY, MINUTE, Refused

MAIN, OTHER = "claude-code", "antigravity"
RULES = "<task>Say yes or no.</task>"
JOBS = [{"name": f"a-{n}", "text": f"Is umbrella {n} red?", "ids": [f"q{n}"]} for n in range(1, 4)]


class Clock:
    now = 1_800_000_000.0

    def __call__(self):
        return self.now

    def on(self, seconds):
        self.now += seconds


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def box(tmp_path, clock):
    settings.write(tmp_path, {"handoff.main": MAIN})
    return handoff.Box(tmp_path, clock=clock)


def post(box, jobs=JOBS, **more):
    return box.post(MAIN, **{"to": OTHER, "title": "umbrellas", "rules": RULES, "jobs": jobs, "answer": "jsonl",
                             "fields": ["id", "red"], **more})["round"]


def seated(box, agent=OTHER, **more):
    return box.hello(agent, model="made-up-1", host="a test", **more)["seat"]


def answer(box, job, red=True):
    ids = job["ids"] or ["-"]
    return box.hand_in(job["job"], job["code"], "".join(json.dumps({"id": i, "red": red}) + "\n" for i in ids))


def pieces(box, number):
    return box.status(MAIN, number)["pieces"]


def place(box, number):
    return box.folder / f"{handoff.ROUND}{number}"


def lives(box, number):
    return place(box, number).is_dir()


def linked(folder, to):
    """*folder* replaced by a link to *to*: on Windows a junction, which needs no rights."""
    folder.rename(folder.with_name("aside"))
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(to), str(folder))
    else:
        folder.symlink_to(to, target_is_directory=True)


# -- off, and who may do what -------------------------------------------------------------------------------------

def test_off_until_the_user_names_the_main_agent(tmp_path, clock):
    with pytest.raises(Refused, match="handoff.main"):
        handoff.Box(tmp_path)
    assert handoff_face.tool(tmp_path, OTHER) is None and handoff_face.tool(tmp_path, MAIN) is None
    handoff.sweep(tmp_path, clock=clock)
    assert not list(tmp_path.iterdir())  # nothing is made for somebody who does not use it


@pytest.mark.parametrize("folder", ["", ".", ".."])
def test_the_folder_is_never_the_data_directory(tmp_path, folder):
    with pytest.raises(settings.ConfigError, match="folder of its own"):
        settings.write(tmp_path, {"handoff.folder": folder})


def test_only_the_main_agent_starts_anything(box):
    number = post(box)
    for call in (lambda: box.post(OTHER, to="codex", title="x", jobs=JOBS), lambda: box.note(OTHER, number, "hello"),
                 lambda: box.take(OTHER, number), lambda: box.stop(OTHER, number), lambda: box.delete(OTHER, number)):
        with pytest.raises(Refused, match="Only the user's main agent"):
            call()
    with pytest.raises(Refused, match="You are the main agent"):
        box.hello(MAIN)
    with pytest.raises(Refused, match="not yourself"):
        post(box, to=MAIN)
    with pytest.raises(Refused, match="no round"):
        box.status("codex", number)  # a third agent does not see it


def test_one_window_of_an_agent_takes_the_work(box, clock):
    post(box)
    first = seated(box)
    with pytest.raises(Refused, match="Another window of antigravity"):
        seated(box)
    second = seated(box, take_over=True)
    with pytest.raises(Refused, match="another window took over"):
        box.next(OTHER, first)
    assert box.next(OTHER, second)["jobs"]
    clock.on(handoff.ON_DUTY + 1)  # gone without a word
    third = seated(box)
    box.bye(OTHER, third, "the user closes the tool")
    assert box.status(MAIN)["rounds"][0]["worker"]["window"] == "left"
    assert seated(box) != third


def test_a_window_its_host_names_finds_its_seat_again(box):
    seat = seated(box, session="s-1")
    assert seated(box, session="s-1") == seat == seated(box, seat=seat)
    with pytest.raises(Refused):
        seated(box, session="s-2")


# -- the work itself ----------------------------------------------------------------------------------------------

def test_from_the_work_to_the_answers(box, clock):
    number = post(box)
    seat = seated(box)
    found = box.next(OTHER, seat, 2)
    assert [job["job"] for job in found["jobs"]] == [f"{number}/a-1", f"{number}/a-2"] and found["waiting"] == 1
    said = handoff_face.told(box, OTHER, seat, found, True)
    assert "umbrella" not in said and "Say yes" not in said  # the window passes files on, not what is in them
    clock.on(150)
    one, two = found["jobs"]
    bad = box.hand_in(one["job"], one["code"])
    assert not bad["accepted"] and "no answer file" in bad["problems"][0]
    with open(one["draft"], "w", encoding="utf-8") as f:
        f.write('```json\n{"id": "q1"}\n{"id": "q9", "red": true}\n```\n')
    assert box.hand_in(one["job"], one["code"])["problems"] == ["Line 1 lacks red.", "Not asked for: q9."]
    with open(one["draft"], "w", encoding="utf-8") as f:
        f.write('{"id": "q1", "red": true}\n')
    assert box.hand_in(one["job"], one["code"])["accepted"] and answer(box, two)["accepted"]
    taken = box.take(MAIN, number)
    assert [(a["job"], a["text"], a["minutes"], a["model"]) for a in taken["answers"]] == [
        ("a-1", '{"id": "q1", "red": true}\n', 2.5, "made-up-1"), ("a-2", '{"id": "q2", "red": true}\n', 2.5, "made-up-1")]
    assert box.take(MAIN, number)["answers"] == [] and len(box.take(MAIN, number, again=True)["answers"]) == 2


@pytest.mark.parametrize("answer, text, wrong", [
    ("xml", "  \n", "empty"), ("xml", "<answer> </answer>", "empty"), ("xml", "It is red.", "one answer element"),
    ("xml", "<answer><red>yes</red></answer> Done.", "one answer element"), ("xml", "<answer>1 < 2</answer>", "not well-formed"),
    ("xml", "<answer><blue/>x</answer>", "lacks the element red"), ("xml", "<answer><red>是红的</red></answer>", "must be in English"),
    ("xml", '<!DOCTYPE a [<!ENTITY b "c">]><answer><red>&b;</red></answer>', "not well-formed"), ("json", "[1]", "not a JSON object"), ("json", '{"red": 1', "not valid JSON"),
    ("jsonl", '{"id": "q1", "red": 1}\n{"id": "q1", "red": 0}\n', "More than one line for q1"), ("jsonl", '{"id":"q2","red":1}', "No line for q1")])
def test_the_form_of_an_answer(answer, text, wrong):
    problems, _ = handoff.checked(answer, ["red"], ["q1"] if answer == "jsonl" else [], text)
    assert wrong in " ".join(problems)


def test_a_piece_out_too_long_goes_out_again_and_a_late_answer_counts(box, clock):
    number = post(box, JOBS[:1])
    seat = seated(box)
    first = box.next(OTHER, seat)["jobs"][0]
    clock.on(20 * MINUTE - 1)
    assert not box.next(OTHER, seat)["jobs"]
    clock.on(1)
    second = box.next(OTHER, seat)["jobs"][0]
    assert second["job"] == first["job"] and second["draft"] != first["draft"]
    clock.on(215 * MINUTE)  # as one did in the mailbox
    assert answer(box, first, red=False)["accepted"]
    assert "already" in answer(box, second, red=True)["say"]
    assert '"red": false' in box.take(MAIN, number)["answers"][0]["text"]


def test_a_piece_given_back_goes_out_again_a_few_times(box):
    number = post(box, JOBS[:1])
    seat = seated(box)
    for turn in range(handoff.TRIES):
        job = box.next(OTHER, seat)["jobs"][0]
        now = box.drop(job["job"], job["code"], "ECONNRESET " + "the connection broke off " * 40)["now"]
        assert now == ("stuck" if turn == handoff.TRIES - 1 else "waiting")
        assert box.drop(job["job"], job["code"])["now"] == now  # said twice, counted once
    assert not box.next(OTHER, seat)["jobs"]
    stuck = box.take(MAIN, number)["stuck"]
    assert stuck[0]["tries"] == handoff.TRIES and stuck[0]["why"].startswith("ECONNRESET") and len(stuck[0]["why"]) == handoff.MAX_WHY
    assert box.take(MAIN, number)["stuck"] == []


def test_no_more_out_than_sub_agents_run(box):
    post(box, [{"text": f"piece {n}"} for n in range(20)], answer="xml", fields=[])
    seat = seated(box)
    assert len(box.next(OTHER, seat, 99)["jobs"]) == handoff.AT_ONCE and not box.next(OTHER, seat, 4)["jobs"]


def test_two_never_get_the_same_piece(box, tmp_path):
    number, got = post(box, [{"text": f"piece {n}"} for n in range(6)], answer="xml", fields=[]), []
    seat = seated(box)
    threads = [threading.Thread(target=lambda: got.extend(j["job"] for j in box.next(OTHER, seat, 1)["jobs"])) for _ in range(6)]
    [t.start() for t in threads], [t.join() for t in threads]
    assert sorted(got) == [f"{number}/{n:03d}" for n in range(1, 7)]


def test_new_rules_for_what_goes_out_from_now_on(box):
    number = post(box)
    seat = seated(box)
    old = box.next(OTHER, seat, 1)["jobs"][0]
    box.post(MAIN, round=number, rules="<task>Say yes, no or unsure.</task>")
    new = box.next(OTHER, seat, 1)["jobs"][0]
    answer(box, old), answer(box, new)
    taken = box.take(MAIN, number)
    assert len({a["rules"] for a in taken["answers"]}) == 2 and "rules changed" in taken["note"]


def test_a_stopped_round_takes_what_was_out(box):
    number = post(box)
    job = box.next(OTHER, seat := seated(box), 1)["jobs"][0]
    assert box.stop(MAIN, number)["withdrawn"] == 2
    assert not box.next(OTHER, seat)["jobs"]
    assert answer(box, job)["accepted"] and pieces(box, number)["not_taken"] == 1
    with pytest.raises(Refused, match="was stopped"):
        box.post(MAIN, round=number, jobs=[{"text": "one more"}])


# -- English, as XML ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("rules, wrong", [
    ("Say yes or no.", "made of elements"), ("<task>a < b</task>", "well-formed XML"), ("<task>判断红不红。</task>", "must be in English"),
    ('<task how="快">Say it.</task>', "must be in English"), ("<task><quote>红</quote> 是红色</task>", "must be in English"),
    ("<rules></rules>", "is empty"), ("", "needs rules"), ('<!DOCTYPE a [<!ENTITY b "c">]><task>&b;</task>', "well-formed XML")])
def test_rules_that_are_not_english_xml(box, rules, wrong):
    with pytest.raises(Refused, match=wrong):
        post(box, rules=rules)
    assert not lives(box, 1)


def test_the_material_stays_as_it_is(box):
    said = "以后别用 tab <b>缩进</b> & 换行 ]]> 完"
    post(box, [{"text": said, "ids": ["q<1"]}], rules="<task>Judge it.</task><case><quote>以后提交都写英文</quote> yes</case>")
    job = box.next(OTHER, seated(box))["jobs"][0]
    work = ET.parse(job["todo"]).getroot()
    assert work.findtext("material").strip() == said and work.findtext("ids") == "q<1"
    assert [child.tag for child in ET.parse(job["rules"]).getroot()] == ["task", "case"]


def test_an_answer_in_words(box):
    post(box, [{"text": "雨伞是红的"}], answer="xml", fields=["red"])
    job = box.next(OTHER, seated(box))["jobs"][0]
    said = "```xml\n<answer><red>yes</red><why>It says <quote>红的</quote>.</why></answer>\n```"
    assert box.hand_in(job["job"], job["code"], said)["accepted"]
    assert box.take(MAIN, 1)["answers"][0]["text"] == said[7:-3]


def test_whatever_an_agent_is_told_is_english_xml(box, tmp_path):
    number = post(box)
    with pytest.raises(Refused, match="must be in English"):
        box.note(MAIN, number, "先别做")
    with pytest.raises(Refused, match="well-formed"):
        box.note(MAIN, number, "a & b")
    seat = seated(box)
    box.note(MAIN, number, "Labels <b>first</b>. The user said <quote>先别做</quote>")
    texts = [handoff_face.guide(box, MAIN), handoff_face.guide(box, OTHER)]
    for most in (1, 8, 8):  # a note and a piece; pieces of another kind too; nothing new
        texts += [handoff_face.told(box, OTHER, seat, found, waits) for found in [box.next(OTHER, seat, most)] for waits in (True, False)]
        post(box, [{"text": "x"}], answer="xml", blind=False) if most == 1 else None
    box.stop(MAIN, number), box.stop(MAIN, number + 1)
    texts.append(handoff_face._to_call(box, {"worker": {"window": "left", "agent": OTHER}})["tell_user"].split("\n", 1)[1])
    for text in texts:
        assert not handoff._not_english(ET.fromstring(text)), text
    assert ET.fromstring(texts[2]).findtext("note/quote") == "先别做" and "<rest>" not in "".join(texts)


# -- what is said ---------------------------------------------------------------------------------------------------

def test_a_note_goes_one_way_and_the_last_unread_one_counts(box):
    number = post(box)
    seat = seated(box)
    box.note(MAIN, number, "You need not do the labels.")
    assert box.note(MAIN, number, "Do the labels after all.")["replaced_unread"] == "You need not do the labels."
    assert [n["note"] for n in box.next(OTHER, seat, 1)["notes"]] == ["Do the labels after all."]
    assert not box.next(OTHER, seat, 1)["notes"]
    for _ in range(handoff.MAX_NOTES - 2):
        box.note(MAIN, number, "more")
    with pytest.raises(Refused, match="takes 20 notes"):
        box.note(MAIN, number, "and more")
    with pytest.raises(Refused, match="at most 500"):
        box.note(MAIN, number, "x" * 501)


def test_the_window_is_told_when_to_stop_asking(box, clock):
    seat = seated(box)
    assert not box.next(OTHER, seat)["rest"]  # checked in before the first work was there
    number = post(box, JOBS[:1])
    job = box.next(OTHER, seat)["jobs"][0]
    assert not box.next(OTHER, seat)["rest"]  # its sub-agent is at work
    answer(box, job)
    clock.on(47 * MINUTE)  # the longest the mailbox's next wave took
    assert not box.next(OTHER, seat)["rest"]
    clock.on(14 * MINUTE)
    assert box.next(OTHER, seat)["rest"]
    post(box, [{"text": "one more", "ids": ["q"]}], round=number, to="", title="", answer="xml", fields=())
    assert box.next(OTHER, seat)["jobs"]
    box.stop(MAIN, number)
    clock.on(20 * MINUTE)
    assert box.next(OTHER, seat)["rest"]  # nothing is open: at once


def test_no_key_goes_to_another_agent(box):
    key = "DEPLOY_TOKEN=9f8e7d6c5b4a3f2e1d0c"
    for call in (lambda: post(box, [{"text": key}], answer="xml"), lambda: post(box, rules=key)):
        with pytest.raises(Refused, match="looks like it holds a key"):
            call()
    assert box.status(MAIN) == {"rounds": []} and not [p for p in box.folder.iterdir() if p.is_dir()]
    number = post(box, JOBS[:1])
    job = box.next(OTHER, seated(box))["jobs"][0]
    box.drop(job["job"], job["code"], f"401 with {key}")
    assert key not in json.dumps(box.status(MAIN, number))


@pytest.mark.parametrize("name", ["../x", "a/b", "con", "NUL.txt", ".hidden", "x" * 65])
def test_a_name_that_is_no_file(box, name):
    with pytest.raises(Refused, match="a name has letters"):
        post(box, [{"name": name, "text": "x"}])


def test_two_pieces_of_one_name_leave_nothing_behind(box):
    with pytest.raises(Refused, match="two pieces named"):
        post(box, [{"name": "a", "text": "x"}, {"name": "A", "text": "y"}], answer="xml")  # one file on Windows
    assert box.status(MAIN) == {"rounds": []} and not lives(box, 1)


def test_a_draft_that_is_a_link(box, tmp_path):
    job = (post(box, JOBS[:1]), box.next(OTHER, seated(box)))[1]["jobs"][0]
    secret = tmp_path / "service.token"
    secret.write_text('{"id": "q1", "red": true}', encoding="utf-8")
    try:
        os.symlink(secret, job["draft"])
    except OSError:
        pytest.skip("this account may not make links")
    assert "is a link" in box.hand_in(job["job"], job["code"])["problems"][0]


# -- when things go: never half used, never not at all ----------------------------------------------------------------

def test_finished_and_taken_goes_after_three_days(box, clock):
    number = post(box, JOBS[:1])
    answer(box, box.next(OTHER, seated(box))["jobs"][0])
    clock.on(3 * DAY)
    assert pieces(box, number)["not_taken"] == 1 and lives(box, number)  # not taken: it stays
    box.take(MAIN, number)
    clock.on(3 * DAY - 1)
    assert lives(box, number) and len(box.take(MAIN, number, again=True)["answers"]) == 1  # looking again counts as use
    clock.on(3 * DAY)
    with pytest.raises(Refused, match="was deleted on .* finished and its answers were taken"):
        box.status(MAIN, number)
    assert not lives(box, number) and box.status(MAIN) == {"rounds": []}  # the refusal above did not undo it
    clock.on(31 * DAY)
    with pytest.raises(Refused, match="no round"):
        box.status(MAIN, number)


def test_unfinished_is_paused_first_and_goes_a_week_later(box, clock):
    number = post(box)
    seat = seated(box)
    clock.on(7 * DAY - 1)
    assert box.status(MAIN, number)["state"] == "open"
    clock.on(1)
    assert box.status(MAIN, number)["state"].startswith("paused") and not box.next(OTHER, seat)["jobs"]
    clock.on(6 * DAY)
    assert box.keep(MAIN, number, 10)["state"] == "open" and len(box.next(OTHER, seat, 1)["jobs"]) == 1
    clock.on(10 * DAY)
    assert box.status(MAIN, number)["state"].startswith("paused")
    clock.on(7 * DAY)
    with pytest.raises(Refused, match="3 pieces were not done, 0 answers not taken"):
        box.take(MAIN, number)
    assert not lives(box, number)


def test_answers_nobody_took_are_not_kept_for_ever(box, clock):
    number = post(box, JOBS[:1])
    answer(box, box.next(OTHER, seated(box))["jobs"][0])
    clock.on(7 * DAY)
    assert box.status(MAIN, number)["state"].startswith("paused")
    clock.on(7 * DAY - 1)
    assert len(box.take(MAIN, number)["answers"]) == 1  # the last moment


def test_a_machine_that_was_off_for_two_months_deletes_nothing_on_waking(box, clock):
    number = post(box)
    clock.on(60 * DAY)
    assert box.status(MAIN, number)["state"].startswith("paused") and lives(box, number)


def test_nothing_goes_while_a_piece_is_out(box, clock):
    number = post(box, JOBS[:1], minutes=240)
    job = box.next(OTHER, seated(box))["jobs"][0]
    assert "if_nobody_does_anything" not in box.status(MAIN, number)
    with pytest.raises(Refused, match="still in use: 1 pieces out"):
        box.delete(MAIN, number)
    answer(box, job)
    with pytest.raises(Refused, match="1 answers not taken"):
        box.delete(MAIN, number)
    box.take(MAIN, number)
    assert box.delete(MAIN, number)["deleted"] and not lives(box, number)


def test_a_late_answer_to_a_paused_round_is_taken_and_gives_it_a_week(box, clock):
    number = post(box, JOBS[:1])
    job = box.next(OTHER, seated(box))["jobs"][0]
    clock.on(7 * DAY)
    assert box.status(MAIN, number)["state"].startswith("paused")
    clock.on(7 * DAY - 1)
    assert answer(box, job)["accepted"]
    clock.on(7 * DAY - 1)
    assert len(box.take(MAIN, number)["answers"]) == 1


def test_the_service_cleans_up_for_nobody(box, clock, tmp_path):
    number = post(box, JOBS[:1])
    answer(box, box.next(OTHER, seated(box))["jobs"][0])
    box.take(MAIN, number)
    settings.write(tmp_path, {"handoff.main": ""})  # turned off since
    clock.on(3 * DAY)
    handoff.sweep(tmp_path, clock=clock)
    assert not lives(box, number) and b"umbrella" not in (box.folder / handoff.FILE).read_bytes().replace(b"umbrellas", b"")


def test_a_folder_removed_by_hand(box):
    number = post(box)
    import shutil

    shutil.rmtree(place(box, number))
    with pytest.raises(Refused, match="removed by hand"):
        box.take(MAIN, number)
    assert post(box) == number + 1


@pytest.mark.skipif(os.name != "nt", reason="elsewhere an open file does not hold its folder")
def test_a_file_open_in_some_program_puts_the_deletion_off(box, clock):
    number = post(box, JOBS[:1])
    answer(box, box.next(OTHER, seated(box))["jobs"][0])
    file = box.take(MAIN, number)["answers"][0]["file"]
    clock.on(3 * DAY)
    with open(file, encoding="utf-8"):
        assert box.status(MAIN, number)["pieces"]["done"] == 1
        with pytest.raises(Refused, match="open in some program"):
            box.delete(MAIN, number)
    with pytest.raises(Refused, match="was deleted"):
        box.status(MAIN, number)


def test_nothing_of_the_users_is_touched_in_a_folder_of_theirs(tmp_path, clock):
    theirs = tmp_path / "work"
    for name in ("2026", "\u00b2", "handoff-round-x", ".handoff-new-notes"):
        (theirs / name).mkdir(parents=True)
        (theirs / name / "taxes.txt").write_text("mine", encoding="utf-8")
    settings.write(tmp_path / "data", {"handoff.main": MAIN, "handoff.folder": str(theirs)})
    box = handoff.Box(tmp_path / "data", clock=clock)
    assert post(box, JOBS[:1]) == 1
    answer(box, box.next(OTHER, seated(box))["jobs"][0])
    box.take(MAIN, 1)
    clock.on(3 * DAY)
    assert box.status(MAIN) == {"rounds": []} and not lives(box, 1) and len(list(theirs.glob("*/taxes.txt"))) == 4


def test_a_box_that_was_moved_is_cleaned_where_it_was(box, clock, tmp_path):
    number = post(box)
    settings.write(tmp_path, {"handoff.folder": "elsewhere"})
    for _ in range(4):
        clock.on(31 * DAY)
        handoff.sweep(tmp_path, clock=clock)
    assert not box.folder.exists() and str(box.folder) not in handoff.folders(tmp_path) and number == 1


def test_what_a_post_left_that_was_ended_in_the_middle(box, clock):
    post(box)
    half = box.folder / f"{handoff.NEW}{int(clock.now)}-abcd" / "todo"
    half.mkdir(parents=True)
    box.status(MAIN)
    assert half.exists()  # somebody may still be writing it
    clock.on(3601)
    box.status(MAIN)
    assert not half.parent.exists()


def test_a_read_only_file_goes_too(box):
    number = post(box, JOBS[:1])
    os.chmod(place(box, number) / "todo" / "a-1.xml", 0o444)
    answer(box, box.next(OTHER, seated(box))["jobs"][0])
    box.take(MAIN, number)
    box.delete(MAIN, number)
    assert not lives(box, number) and not list(box.folder.glob(f"{handoff.GONE}*"))


@pytest.mark.parametrize("name", ["todo", "done"])
def test_a_link_laid_in_place_of_a_folder(box, tmp_path, name):
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "a-1.jsonl").write_text("not for them", encoding="utf-8")
    number = post(box, JOBS[:1])
    job = box.next(OTHER, seated(box))["jobs"][0]
    if name == "done":
        answer(box, job)
    linked(place(box, number) / name, outside)
    for call in ((lambda: box.post(MAIN, round=number, jobs=[{"name": "x", "text": "x"}])) if name == "todo" else
                 (lambda: box.take(MAIN, number)),):
        with pytest.raises(Refused, match="is a link to somewhere else"):
            call()
    assert [p.name for p in outside.iterdir()] == ["a-1.jsonl"]


# -- found by the review of 2026-12-30 ----------------------------------------------------------------------------------

def test_a_window_told_to_rest_has_to_be_called_again(box, tmp_path):
    seat = seated(box)
    number = post(box, JOBS[:1])
    answer(box, box.next(OTHER, seat)["jobs"][0])
    box.stop(MAIN, number)
    assert box.next(OTHER, seat)["rest"]
    made = handoff_face.act(box, MAIN, "post", {"to": OTHER, "title": "more", "rules": RULES, "jobs": [{"text": "x"}]})
    assert made["worker"]["window"] == "left" and "tell_user" in made
    assert box.next(OTHER, seat)["jobs"]  # called, it goes on with the seat it has
    assert "tell_user" not in handoff_face.act(box, MAIN, "note", {"round": made["round"], "text": "x"})


def test_a_piece_that_is_out_keeps_its_rules(box):
    number = post(box, rules="<task>The first rules.</task>")
    seat = seated(box)
    old = box.next(OTHER, seat, 1)["jobs"][0]
    box.post(MAIN, round=number, rules="<task>The second rules.</task>")
    new = box.next(OTHER, seat, 1)["jobs"][0]
    for job, rules in ((old, "The first rules."), (new, "The second rules.")):
        with open(job["rules"], encoding="utf-8") as f:
            assert f.read() == f"<rules>\n<task>{rules}</task>\n</rules>\n"
    with pytest.raises(Refused, match="two pieces named"):
        box.post(MAIN, round=number, rules="<task>The third rules.</task>", jobs=[JOBS[0]])
    assert box.next(OTHER, seat, 1)["jobs"][0]["rules"] == new["rules"]  # refused as a whole


def test_the_next_main_agent_takes_what_the_last_one_asked_for(box, clock, tmp_path):
    number = post(box, JOBS[:1])
    answer(box, box.next(OTHER, seated(box))["jobs"][0])
    settings.write(tmp_path, {"handoff.main": "Codex"})
    after = handoff.Box(tmp_path, clock=clock)
    assert len(after.status("codex")["rounds"]) == 1 and len(after.take("codex", number)["answers"]) == 1
    with pytest.raises(Refused, match="Only the user's main agent"):
        after.take(MAIN, number)


def test_a_new_window_gets_what_the_lost_one_had_out(box, clock):
    post(box, minutes=240)
    seat = seated(box)
    lost = box.next(OTHER, seat, 8)["jobs"]
    clock.on(60 * MINUTE)
    with pytest.raises(Refused, match="Another window"):  # not silent: some tools let a window do nothing while sub-agents run
        seated(box)
    found = box.next(OTHER, seated(box, take_over=True), 8)["jobs"]
    assert [job["job"] for job in found] == [job["job"] for job in lost]
    assert answer(box, lost[0])["accepted"] and "already" in answer(box, found[0])["say"]


def test_another_model_from_now_on(box):
    number = post(box)
    seat = seated(box)
    first = box.next(OTHER, seat, 1)["jobs"][0]
    assert box.hello(OTHER, seat=seat, model="made-up-2")["seat"] == seat
    second = box.next(OTHER, seat, 1)["jobs"][0]
    answer(box, second), answer(box, first)
    assert [(a["model"], a["host"]) for a in box.take(MAIN, number)["answers"]] == [("made-up-1", "a test"), ("made-up-2", "a test")]


def test_small_things(box, tmp_path):
    assert handoff.checked("jsonl", [], [], "```\n```\n")[0] == ["The answer is empty."]
    assert handoff.checked("jsonl", [], [], json.dumps({"a": "x\u2028y"}, ensure_ascii=False))[0] == []
    with pytest.raises(Refused, match="is not index"):
        post(box, [{"name": "index", "text": "x"}])
    number = post(box, JOBS[:1], to="Antigravity")
    assert handoff_face.act(box, "Antigravity", "status", {})["rounds"][0]["round"] == number
    for wrong in ("1", "1.0", 1.5):
        with pytest.raises(Refused, match="a round's number"):
            box.status(MAIN, wrong)
    settings.write(tmp_path, {"handoff.main": "off"})
    assert settings.load(tmp_path).values["handoff"]["main"] == ""


def test_a_long_copy_holds_nobody_up(box, tmp_path, monkeypatch):
    number = post(box, JOBS[:2])
    one, two = box.next(OTHER, seated(box))["jobs"]
    answer(box, one)
    copy = handoff.Box._copy

    def slow(self, about, out):
        assert answer(box, two)["accepted"]  # another process hands in meanwhile
        copy(self, about, out)

    monkeypatch.setattr(handoff.Box, "_copy", slow)
    assert box.take(MAIN, number, out=tmp_path / "mine")["pieces"]["not_taken"] == 1


# -- the two ways in --------------------------------------------------------------------------------------------------

def test_each_side_is_shown_its_own_actions(box, tmp_path):
    main, other = (handoff_face.tool(tmp_path, agent)[2]["properties"] for agent in (MAIN, OTHER))
    assert "post" in main["action"]["enum"] and "post" not in other["action"]["enum"] and "jobs" not in other
    assert set(main) | set(other) <= {*handoff_face._ARGS, "action", "jobs", "fields"}
    for agent in (MAIN, OTHER):
        assert len(json.dumps(handoff_face.tool(tmp_path, agent))) < 2400  # every session of a user who turned it on pays for it
        assert "--data-dir" in handoff_face.guide(box, agent)


def test_the_tool(box, tmp_path):
    made = handoff_face.called(tmp_path, MAIN, {"action": "post", "to": OTHER, "title": "t", "jobs": [{"text": "3"}],
                                                "rules": "<task>Count up to the number.</task>",
                                                "minutes": 30.0})
    assert made["round"] == 1 and "antigravity" in made["tell_user"] and "guide --agent antigravity" in made["tell_user"]
    seat = handoff_face.called(tmp_path, OTHER, {"action": "hello", "model": "m"}, session="s")["seat"]
    said = handoff_face.called(tmp_path, OTHER, {"action": "next", "seat": seat, "most": 1.0})["say"]
    code = re.search(r"--code (\w+)", said)[1]
    assert handoff_face.called(tmp_path, OTHER, {"action": "hand_in", "job": "1/001", "code": code, "result": "<answer>1 2 3</answer>"})["accepted"]
    with pytest.raises(Refused, match="does not take out"):  # it names no path to write to, and says so before anything counts as taken
        handoff_face.called(tmp_path, MAIN, {"action": "take", "round": 1, "out": str(tmp_path / "outside")})
    assert handoff_face.called(tmp_path, MAIN, {"action": "take", "round": 1.0})["answers"][0]["text"] == "<answer>1 2 3</answer>\n"
    said = handoff_face.called(tmp_path, OTHER, {"action": "next", "seat": seat})["say"]
    assert "This call did not wait" in said and f"--seat {seat} --wait 540" in said  # else a window asks without end
    for args, wrong in (({"action": "next"}, "seat"), ({"action": "sing"}, "action is one of"), ({}, "action is one of"),
                        ({"action": "bye", "seat": seat, "loud": True}, "loud")):
        with pytest.raises(Refused, match=wrong):
            handoff_face.called(tmp_path, OTHER, args)


def test_the_command_line(tmp_path, capsys, monkeypatch):
    def run(*words, code=0):
        assert __main__.main(["handoff", *words, "--data-dir", str(tmp_path)]) == code
        out = capsys.readouterr()
        return out.out if code == 0 else json.loads(out.err)["error"]

    assert "The handoff box is off" in run("status", "--agent", MAIN, code=1)
    settings.write(tmp_path, {"handoff.main": MAIN, "approvals.language": "zh"})
    (tmp_path / "rules.xml").write_text(RULES, encoding="utf-8")
    (tmp_path / "jobs.jsonl").write_text("\n".join(json.dumps(job) for job in JOBS), encoding="utf-8")
    (tmp_path / "more.jsonl").write_text('{"text": "Is umbrella 4 red?", "ids": ["q4"]}', encoding="utf-8")
    made = json.loads(run("post", "--agent", MAIN, "--to", OTHER, "--title", "umbrellas", "--rules", str(tmp_path / "rules.xml"),
                          "--jobs", str(tmp_path / "jobs.jsonl"), "--answer", "jsonl", "--fields", "id, red"))
    assert made["added"] == 3 and made["tell_user"].startswith("把下面这段贴到 antigravity 的窗口：\n<handoff from")
    assert "hello --agent antigravity" in run("guide", "--agent", OTHER) and "post --to" in run("guide", "--agent", MAIN)
    seat = json.loads(run("hello", "--agent", OTHER, "--model", "made-up-1"))["seat"]
    said = run("next", "--agent", OTHER, "--seat", seat, "--most", "2", "--wait", "5")
    assert said.count("<order job=") == 2
    box, back = handoff.Box(tmp_path), []
    last = box.next(OTHER, seat)["jobs"][0]
    monkeypatch.setattr(handoff_face.time, "sleep", lambda _: back or back.append(answer(box, last)))
    waited = run("next", "--agent", OTHER, "--seat", seat, "--wait", "30")  # comes back with the hand-in, not after 30 seconds
    assert back[0]["accepted"] and '<do out="2">' in waited and "at work on 1/a-1, 1/a-2." in waited
    for draft, job, code in re.findall(r"Write the answer to <file>(\S+)</file> .*\n.*hand-in (\S+) --code (\w+)", said):
        with open(draft, "w", encoding="utf-8") as f:
            f.write(json.dumps({"id": "q" + job[-1], "red": True}))
        assert json.loads(run("hand-in", job, "--code", code))["accepted"]
    assert json.loads(run("wait", "1", "--agent", MAIN, "--least", "3", "--seconds", "5"))["because"] == "3 answers to take"
    out = tmp_path / "mine"
    out.mkdir()
    (out / "a-1.jsonl").write_text("something of mine", encoding="utf-8")
    assert "says something else" in run("take", "1", "--agent", MAIN, "--out", str(out), code=1)
    (out / "a-1.jsonl").unlink()
    assert json.loads(run("take", "1", "--agent", MAIN, "--out", str(out)))["answers"]["copied"] == 3
    assert sorted(p.name for p in out.iterdir()) == ["a-1.jsonl", "a-2.jsonl", "a-3.jsonl", "index.jsonl"]
    run("post", "--agent", MAIN, "--round", "1", "--jobs", str(tmp_path / "more.jsonl"))
    assert "still in use" in run("delete", "1", "--agent", MAIN, code=1)
    assert "Only the user" in run("delete", "1", "--agent", MAIN, "--force", code=1)
