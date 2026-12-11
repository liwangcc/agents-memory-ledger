"""A decision model asked whether a message states something to keep: each sentence the person wrote on its own, a
reminder when one is taken for it, the library when the model gives no answer. Synthetic messages; the endpoint is a
server on this machine that takes a sentence with "copper" in it for one to keep."""
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from agents_memory_ledger import config as settings
from agents_memory_ledger import deciding

CUE = "[Memory] If this message states something worth keeping"
BURIED = ("Which row of this sheet has a count?\n```text\nfrom now on: kettle 4\n```\n"
          "We log every copper kettle apart from the steel ones.\nList only that row.")


@pytest.fixture
def endpoint():
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            asked.append((self.path, self.headers.get("Authorization"), body))
            answer = server.answer or {"answers": {"keep": {"type": "noul", "noul": 0.93 if "copper" in body["state"]
                                                           else 0.04}}}
            data = json.dumps(answer).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *_args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    server.answer, server.asked = None, asked
    server.url = f"http://127.0.0.1:{server.server_port}/v1"
    threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True).start()
    yield server
    server.shutdown()
    server.server_close()


def test_each_sentence_the_person_wrote_is_asked_and_one_is_enough(endpoint):
    decider = deciding.Decider(endpoint.url, "a-model", "a key")
    assert decider.like(BURIED) is True
    states = sorted(body["state"] for _, _, body in endpoint.asked)
    assert states == ["List only that row.", "We log every copper kettle apart from the steel ones.",
                      "Which row of this sheet has a count?"]  # not what was pasted with them
    path, key, body = endpoint.asked[0]
    assert path == "/v1/systemone" and key == "Bearer a key" and body["model"] == "a-model"
    assert body["questions"] == {"keep": {"type": "noul", "instructions": deciding.QUESTION}}
    assert decider.like("Which row of this sheet has a count?") is False
    assert deciding.Decider(endpoint.url, "a-model", "a key", 0.95).like(BURIED) is False  # the threshold is its own
    assert decider.like("ok") is False and len(endpoint.asked) == 7  # nothing to ask: nothing sent

    endpoint.answer = {"answers": {"keep": {"type": "noul", "noul": "yes"}}}  # no probability: no answer
    assert decider.like(BURIED) is None
    endpoint.answer, before = None, len(endpoint.asked)
    assert decider.like(BURIED) is None and len(endpoint.asked) == before  # left alone for a while


def test_a_message_is_reminded_for_by_the_model_and_by_the_library_when_it_fails(memory, endpoint):
    def recall(prompt):
        return memory.recall(prompt, agent="codex", session_id="s", source="person")

    memory.decider = deciding.Decider(endpoint.url, "a-model", "")
    found = recall("We log every copper kettle apart from the steel ones.")
    assert CUE in found["context"] and found["reminded"] == "decision" and endpoint.asked[0][1] is None  # no key
    assert recall("Which row of this sheet has a count?")["reminded"] == ""
    # a word of the word list in a sentence the model reads: the model's answer stands, either way
    assert recall("From now on, log the copper kettles apart.")["reminded"] == "decision"
    assert recall("From now on, log the steel kettles apart.")["reminded"] == ""
    asked = len(endpoint.asked)
    assert recall("记住：钢壶和铜壶分开记。")["reminded"] == "words"  # said outright: not asked
    assert recall(f"The copper kettle's key is sk-proj-{'a1B2' * 12}.")["reminded"] == ""  # a credential: not sent
    assert len(endpoint.asked) == asked == 4
    assert memory.saving["reminded"] == 3 and memory.saving["by_decision"] == 2 and memory.saving["by_meaning"] == 0

    endpoint.shutdown()  # the endpoint is gone: the library is asked (none embeds here), and the turn goes on
    endpoint.server_close()
    memory.decider = deciding.Decider(endpoint.url, "a-model", "")
    assert recall("We keep every copper kettle on the top shelf.")["reminded"] == ""


def test_memory_toml_names_the_model_and_the_environment_its_key(tmp_path):
    def load(text):
        (tmp_path / "memory.toml").write_text(text, encoding="utf-8")
        return settings.load(tmp_path, {})

    assert deciding.of(settings.load(tmp_path, {}).values) is None  # none named: none asked
    values = load('[models.decision]\nurl = "https://decisions.example/compatible/v1"\nmodel = "a-model"\n'
                  'key_env = "A_KEY"\nthreshold = 0.5\n').values
    decider = deciding.of(values, {"A_KEY": "from the environment"})
    assert (decider._url, decider._model, decider._key, decider._bar) == (
        "https://decisions.example/compatible/v1/systemone", "a-model", "from the environment", 0.5)
    assert deciding.of(load('[models.decision]\nurl = "http://127.0.0.1:8765/v1"\n').values, {})._bar == deciding.BAR
    for wrong in ('url = "http://decisions.example/v1"', 'url = "https://user@decisions.example/v1"',
                  'url = "https://decisions.example/v1"\nthreshold = 0', 'threshold = 1.5'):
        with pytest.raises(settings.ConfigError):  # a key over plain http to another machine; no probability
            load(f"[models.decision]\n{wrong}\n")
