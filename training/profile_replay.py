"""Verify current profile-aware code against a separate, pinned replay registration.

Original receipts, scores and training data stay byte-identical. Only paths in this
registration have a successor. Never use a current hash to populate a historic field.
"""
from pathlib import Path
from scenario_keywords import ROOT, SPEC, load, require
from task_recall import sha
from v4_data import file_sha

REGISTRATION = SPEC / "profile-replay-20261218.json"
REPLAY_SHA = "723a9fd360da67e09c6a1f4bd322f9501b391e768cf22b0f1511d6a81bf5de55"
RULE = "src/agents_memory_ledger/engine/semantic/judged_recall.py"
# Each names the one before it as its parent, oldest first: the sidecar's routes, then a long message's sentences,
# then no unread facts for a message, then 32 sentences and messages with commas alone, then the 0.6B retired, then its
# settings read without an error, then a late recall, then a message's dates worked out, then a search's second round,
# then a request's pairs read in one pass and a sure judge heard over the name check, then the daily review's two
# changes, then one line and one pass for a recall, two sentences in a row, and facts far behind the best left out,
# then the agent's last reply and what it does looked up too, and given facts given again after a compaction,
# then a message that means nothing by itself asked about before a fact is given on little,
# then a fact whose name a message says read with the part of it that says it,
# then the names read in the pass that reads the message,
# then an adapter with a scale and limits of its own, for short messages and for longer ones,
# then the fact that reads best of all given on less,
# then a port taken without a look-up of the host's name,
# then a deeper look for a message that got nothing, read a few pairs at a time,
# then the settings of the handoff box, which recall does not read,
# then the names of the other facts behind a search the agent asked for, and no pointers under a message any more,
# then a profile of its own for hs that picks and the 4B that decides,
# then what a tool did read in the background, for a host that can say nothing beside its result, and given only when it asks.
SUCCESSORS = (("profile-replay-20261220.json", "3555babc888dfcd747ae644ecb6ea69842a32b32dac43f627170a6455e4b4424"),
              ("profile-replay-20261222.json", "6672970d47fed6491823c53b7e241771c923ee0f9739bfbbe0e0bf7c55450210"),
              ("profile-replay-20261222b.json", "9948079af10782dfb6cd245d35d28035f9994b80b0c9a0174881d9899b220dca"),
              ("profile-replay-20261222c.json", "e914d3c7423adb873892b48d7bab1bda50309eede689bf38521f63308ef9d1a0"),
              ("profile-replay-20261222d.json", "239f343fda386b02a19c8d41527e0e648a972f8d04e43d21b974cccb2cea67ee"),
              ("profile-replay-20261222e.json", "8c0a102b3a1a43b6b3d16323f36ba98c684ff570442541da10fed488db92cc88"),
              ("profile-replay-20261222f.json", "b2010ec66b0167f24529e13df134d088f37ee92644ecbfdf66155a5913ef78b6"),
              ("profile-replay-20261222g.json", "9e268c26162d12ef32f7658a761b3104fbc226aed682c6dd774f8315477ddd07"),
              ("profile-replay-20261223.json", "e1eb2395f67c7e8b48b04cf18a03e112b638208fd5b3251d26b357d6d85c7680"),
              ("profile-replay-20261223b.json", "254bbfce50c88c900ffe6f9b6401deb1f25097e42692c45c2ad2106b7f2fab45"),
              ("profile-replay-20261223c.json", "ff52ff421cf60860a2d55e571f49c53845aa4c53b9ff8a4a22aa5ac87d61a3e9"),
              ("profile-replay-20261223d.json", "03097f24c278e3b372aa88b42b20fe81b1f34151713e0a21e38015e77ef55142"),
              ("profile-replay-20261224.json", "5997175533fcc94e5a0aac01e7d203aacea2abe15a93391eb5e53f5ae1f895e8"),
              ("profile-replay-20261224b.json", "eb81a789db34dffb40c00333f9dbbfa218fc7d562fdd372dc6f08786cd65bf70"),
              ("profile-replay-20261225.json", "41add33354b070b96204feb1840a27dd5c2645df47a6275b050f373436d27df1"),
              ("profile-replay-20261228.json", "f403cab510aace128810522ea99f322851ff2abf4b98b698407867a8f921ad9d"),
              ("profile-replay-20261228b.json", "af10d3c8bcc8c989460d97e79c8e533184957d81c1c1eda4eb5c28bea6718654"),
              ("profile-replay-20261228c.json", "ad23737c1039dbdef81a9fba049aec3ab3dc6da16015324cebb8b60c99d5dc44"),
              ("profile-replay-20261228d.json", "b24cd7ac4031b7e08641f723401a7aac3857dc98a3bd610e2bff190650fa0ee1"),
              ("profile-replay-20261229.json", "0f83a5aa9b9f1cfd605735f4a5343c87d68b15600714089a9b2abf9cc8263140"),
              ("profile-replay-20261229b.json", "599ebe1d1ffa9b360797e3d28940505307144c1681451eb0ec616e9c103785b9"),
              ("profile-replay-20261230.json", "0efce522f17c862c37b0754488e4f95f35ea38685ca5a18ac7ec5ab51795a3ae"),
              ("profile-replay-20270101.json", "78b93b556236c7f56a83d05711fd168f9ce995b5b0fda0b46e4a473ecceb535d"),
              ("profile-replay-20270102.json", "a40c4fee6c5d198b89a2f0d1b048a7ec77aedd72e32ba45edcf72fa70b578669"))


def verified():
    require(file_sha(REGISTRATION) == REPLAY_SHA, "profile replay registration changed")
    link = load(REGISTRATION)
    link["previous"] = {name: {digest} for name, digest in link["current"].items()}
    parent = REPLAY_SHA
    for file, pin in SUCCESSORS:
        require(file_sha(SPEC / file) == pin, f"successor registration changed: {file}")
        new = load(SPEC / file)
        require(new["parent"] == parent and
                all(link["current"].get(k, v) == v for k, v in new["previous"].items()), f"parent drift: {file}")
        for name, digest in new["previous"].items():
            link["previous"].setdefault(name, set()).add(digest)
        link["current"].update(new["current"])
        link["sources"].update(new["sources"])
        parent = pin
    for group in ("sources", "current"):
        for name, digest in link[group].items():
            require(file_sha(ROOT / name) == digest, f"profile replay drift: {name}")
    code = (ROOT / RULE).read_bytes()
    require(sha(code[code.index(b"def two_hop_tokens("):]) == link["two_hop_definition_sha256"],
            "two-hop implementation changed")
    return link


def current_files(recorded):
    """Translate only the reviewed hashes. Unlisted inputs still require exact equality."""
    link = verified()
    result = dict(recorded)
    for name in recorded.keys() & link["current"].keys():
        known = {link["original"].get(name), link["current"][name], *link["previous"].get(name, ())}
        require(recorded[name] in known,
                f"unknown profile replay origin: {name}")
        result[name] = link["current"][name]
    return result


def matches(path, recorded):
    path = Path(path).resolve()
    name = path.relative_to(ROOT).as_posix()
    return current_files({name: recorded})[name] == file_sha(path)
