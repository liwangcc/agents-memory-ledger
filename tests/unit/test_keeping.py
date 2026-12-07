"""The reminder to save, told by meaning: a message is compared with the library of messages that state something to
keep and of ordinary ones (keeping.txt) through the store's embedding model. No model here: an embedder that puts the
library's two kinds on two axes, and each test sentence where the test says."""
from agents_memory_ledger import core, keeping

CUE = "[Memory] If this message states something worth keeping"
KEEP, PLAIN = keeping.lists()
RULE = "Tabs in Go files, two spaces everywhere else."  # nothing the word list knows
ASK = "Where is the copper telescope kept?"


def embedder(near_keep=(RULE,), asked=None):
    """Unit vectors: a line to keep on one axis, an ordinary one on the other, a sentence of *near_keep* close to the
    first and any other sentence close to the second. *asked*: the texts of each request, noted."""
    def embed(texts, seconds):
        if asked is not None:
            asked.append(list(texts))
        return [[1.0, 0.0] if text in KEEP else [0.0, 1.0] if text in PLAIN else
                [0.8, 0.6] if text in near_keep else [0.6, 0.8] for text in texts]
    return embed


def test_the_library_holds_two_kinds_the_word_list_agrees_with():
    assert len(KEEP) >= 30 and len(PLAIN) >= 30 and not set(KEEP) & set(PLAIN)
    assert len(set(KEEP)) == len(KEEP) and len(set(PLAIN)) == len(PLAIN)
    # an ordinary line the word list reminds for would be told two ways
    assert [line for line in PLAIN if core._KEEPS.search(line)] == []
    assert keeping.lists("[keep]\n# a note\n a \n\n[plain]\nb\n") == (["a"], ["b"])


def test_a_sentence_closer_to_a_line_to_keep_brings_the_reminder():
    """Nothing reads so until the library is embedded (in the background, started by the first message); then one
    sentence of a message is enough, between sentences that are ordinary. A sidecar that fails is left alone a while."""
    asked = []
    library = keeping.Library(embedder(asked=asked))
    assert library.like(RULE, 1.0) is False
    library._loading.join(5)
    assert library.vectors is not None and all(len(batch) <= 16 for batch in asked)
    assert [text for batch in asked for text in batch] == KEEP + PLAIN
    assert library.like(RULE, 1.0) and not library.like(ASK, 1.0) and not library.like("ok", 1.0)
    assert library.like(f"Fix the failing test first.\n{RULE}\nThen run the build", 1.0)
    assert keeping.pieces("好。把构建跑一遍；然后看日志吗？" + "x" * 300) == ["把构建跑一遍；", "然后看日志吗？", "x" * 200]
    assert len(keeping.pieces("\n".join(f"line number {n}" for n in range(40)))) == 12

    def down(texts, seconds):
        raise ConnectionRefusedError("no sidecar")

    library._embed = down
    assert library.like(RULE, 1.0) is False and library._again > 0
    library._embed = embedder()
    assert library.like(RULE, 1.0) is False  # not asked again yet


def test_a_message_the_word_list_misses_is_reminded_for_where_a_sidecar_embeds(memory, monkeypatch):
    def said(prompt):
        return memory.recall(prompt, agent="codex", session_id="s", source="person")["context"]

    asked = []
    memory._keeping = keeping.Library(embedder(asked=asked))
    assert CUE not in said(RULE) and asked == []  # no sidecar for this store: nothing is sent anywhere
    monkeypatch.setattr(memory.provider, "_sem_enabled", True)
    monkeypatch.setattr(memory.provider, "prefetch", lambda query, session_id="": "")  # the engine's own lookups aside
    memory._keeping.load()
    asked.clear()
    assert CUE in said(RULE) and CUE not in said(ASK)
    assert CUE in said("From now on, write commit messages in English.")  # the word list's: nothing is embedded for it
    secret = f"{RULE} The key is sk-proj-{'a1B2' * 12}."
    assert memory._engine._orig._secret_in(secret) and CUE not in said(secret)
    assert asked == [[RULE], [ASK]]
    assert memory.saving["reminded"] == 2 and memory.saving["by_meaning"] == 1

    def late(query, session_id=""):  # the sidecar let this recall's own lookup run out of time
        memory._asked.append(("/candidates", "TimeoutError"))
        return ""

    monkeypatch.setattr(memory.provider, "prefetch", late)
    assert CUE not in said(RULE) and asked == [[RULE], [ASK]]  # it is not asked a second time in that recall
