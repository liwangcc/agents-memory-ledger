"""Measure how well a decision model recognizes messages that state something to keep. By default, ask the same
yes/no question of each sentence the library would compare and use the highest probability for the message.
Set DECIDE_WHOLE=1 to ask once per message using the text from keeping.written().
Run the local models with a Python that has torch and transformers:

    python benchmarks/decide.py reranker DIR FILE [FILE ...]   Qwen3-Reranker-0.6B, the judge a sidecar may hold already
    python benchmarks/decide.py eos DIR FILE [FILE ...]        vllm-sr/Decision-2.0-Eos-0.8B (runs the repo's own code)
    python benchmarks/decide.py chinese DIR FILE [FILE ...]    quincyqiang/chinese-decision-0.8b
    python benchmarks/decide.py head HEAD FILE [FILE ...]      logistic head on the local sidecar's embeddings
    python benchmarks/decide.py lora BASE ADAPTER FILE [FILE ...]  local Qwen yes/no student

Run the Qwen subscription models with QWEN_BASE_URL and QWEN_API_KEY set:

    python benchmarks/decide.py decision-model FILE [FILE ...]
    python benchmarks/decide.py decision-model-preview FILE [FILE ...]
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from agents_memory_ledger import deciding, keeping  # noqa: E402 - stdlib only: no need to install the package

QUESTION = deciding.QUESTION  # the one the service asks: what is measured here is what it does
QUESTION_ZH = ("这条用户发给助手的消息，是否说了用户希望以后的会话里仍被记住的事：他的偏好或规矩、一个决定、一次更正、"
               "关于他自己、他身边的人或他的项目的事实，或者一件先搁置以后再办的事？提问、只管这一轮的任务、"
               "只管这一次回复怎么写的要求都不算。")
BARS = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


def reranker(path: str):
    """As the sidecar's judge reads a pair (engine/semantic/managed_server.py): the probability of yes over yes and no."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    yes, no = tok.convert_tokens_to_ids(["yes", "no"])
    head = ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the '
            'Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n')
    tail = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def ask(sentences: list[str]) -> list[float]:
        texts = [f"{head}<Instruct>: {QUESTION}\n<Query>: Is this a message to keep?\n<Document>: {one}{tail}"
                 for one in sentences]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.inference_mode():
            logits = model(**enc, use_cache=False).logits[:, -1].float()
        return torch.softmax(logits[:, [no, yes]], dim=1)[:, 1].tolist()

    return ask


def eos(path: str):
    """The card's own call: system_one(state, questions), one noul question. It does not show an answer's shape."""
    from pathlib import PurePosixPath, WindowsPath
    from unittest.mock import patch

    from transformers import AutoModel

    root = Path(path).resolve()
    if isinstance(root, WindowsPath):
        relative_to = WindowsPath.relative_to

        def posix_backbone_relative(file, *other, **kwargs):
            relative = relative_to(file, *other, **kwargs)
            # Eos hashes these paths using POSIX spelling in the published manifest.
            if other == (root,) and relative.parts[:1] == ("backbone",):
                return PurePosixPath(relative.as_posix())
            return relative

        with patch.object(WindowsPath, "relative_to", posix_backbone_relative):
            model = AutoModel.from_pretrained(root, trust_remote_code=True, device_map="auto")
    else:
        model = AutoModel.from_pretrained(root, trust_remote_code=True, device_map="auto")

    def ask(sentences: list[str]) -> list[float]:
        found = []
        for one in sentences:
            answer = model.system_one(state=one, questions={"keep": {"type": "noul", "instructions": QUESTION}})
            answer = answer["answers"]["keep"]
            value = answer.get("noul") if isinstance(answer, dict) else answer  # as its siblings name it
            if not isinstance(value, (int, float)):
                sys.exit(f"An answer of this model is not read yet; it looks like this: {answer!r}")
            found.append(float(value))
        return found

    return ask


def chinese(path: str):
    """The card's prompt, the letters' logits at the last position, its temperature: the probability of B (是)."""
    import json

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(path, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(
        path, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()
    no, yes = (tok.encode(letter, add_special_tokens=False)[0] for letter in "AB")
    config = json.loads((Path(path) / "decision_config.json").read_text(encoding="utf-8"))
    temperature = config["temperature"]

    def ask(sentences: list[str]) -> list[float]:
        texts = [tok.apply_chat_template([{"role": "user", "content": (
            f"待判断的上下文：\n{one}\n\n问题：\n{QUESTION_ZH}\n\n候选项：\nA: false — 否\nB: true — 是\n"
            "只返回候选项对应的字母。")}], tokenize=False, add_generation_prompt=True, enable_thinking=False)
            for one in sentences]
        enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        with torch.inference_mode():
            logits = model(**enc, use_cache=False).logits[:, -1].float()
        return torch.softmax(logits[:, [no, yes]] / temperature, dim=1)[:, 1].tolist()

    return ask


def qwen(model: str):
    """Read the probability of yes from the subscription's System One response."""
    import json
    from urllib.error import HTTPError, URLError
    from urllib.parse import urlsplit
    from urllib.request import HTTPRedirectHandler, Request, build_opener

    base = os.environ.get("QWEN_BASE_URL", "").rstrip("/")
    key = os.environ.get("QWEN_API_KEY")
    if not base or not key:
        sys.exit("Set QWEN_BASE_URL and QWEN_API_KEY to run the subscription models.")
    try:
        url = urlsplit(base)
        if url.scheme != "https" or not url.hostname or url.username or url.query or url.fragment:
            raise ValueError
        _ = url.port
    except ValueError:
        sys.exit("QWEN_BASE_URL must be an HTTPS API base URL.")
    endpoint = base + "/systemone"

    class NoRedirect(HTTPRedirectHandler):
        def redirect_request(self, *args, **kwargs):
            return None

    opener = build_opener(NoRedirect())

    def probability(text: str) -> float:
        payload = {"model": model, "state": text, "questions": {"keep": {"type": "noul", "instructions": QUESTION}}}
        request = Request(endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
                          headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
        for attempt in range(1, 4):
            try:
                with opener.open(request, timeout=30) as response:
                    body = json.load(response)
                break
            except HTTPError as exc:
                error = exc.read(8000).decode("utf-8", "replace").replace(key, "[REDACTED]")
                error = error.replace(base, "[REDACTED]").replace(url.netloc, "[REDACTED]")
                print(f"{model} attempt {attempt}: HTTP {exc.code} {error}", file=sys.stderr)
                if attempt == 3 or (exc.code != 429 and not 500 <= exc.code < 600):
                    sys.exit(1)
            except (URLError, TimeoutError) as exc:
                print(f"{model} attempt {attempt}: {type(exc).__name__}", file=sys.stderr)
                if attempt == 3:
                    sys.exit(1)
            except (ValueError, OSError) as exc:
                sys.exit(f"{model}: {type(exc).__name__} reading the System One response.")
            time.sleep(2 ** (attempt - 1))

        answer = body.get("answers", {}).get("keep", {})
        score = answer.get("noul")
        if (body.get("model") != model or answer.get("type") != "noul" or
                type(score) not in (float, int) or not 0 <= score <= 1):
            sys.exit(f"{model}: unexpected System One response for answers.keep.noul.")
        return float(score)

    def ask(texts: list[str]) -> list[float]:
        return [probability(text) for text in texts]

    return ask


def head(path: str):
    """The head trained over the store's own embedding model (training/keeping/head.py): the sidecar of the default
    data directory must be up, and no torch is needed."""
    import numpy as np

    from agents_memory_ledger import config as settings
    from agents_memory_ledger import sidecar

    saved = np.load(path)
    config = settings.load(None)
    url, store = sidecar.address(config), sidecar.store_id(config.file(config.values["storage"]["database"]))

    def ask(sentences: list[str]) -> list[float]:
        vectors = np.asarray([vector for start in range(0, len(sentences), keeping._BATCH) for vector in sidecar.send(
            url, store, "/embed", {"texts": sentences[start:start + keeping._BATCH]},
            keeping._LOAD_SECONDS)[1]["vectors"]])
        return (1 / (1 + np.exp(-(vectors @ saved["weights"] + saved["bias"])))).tolist()

    return ask


MODELS = {"reranker": reranker, "eos": eos, "chinese": chinese, "head": head}
QWEN_MODELS = ("decision-model", "decision-model-preview")


def main() -> None:
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    model = sys.argv[1]
    if model in QWEN_MODELS:
        ask = qwen(model)
        files = sys.argv[2:]
    elif model == "lora" and len(sys.argv) >= 5:
        if "--report-dir" in sys.argv[4:]:
            from keeping_report import run
            run(sys.argv[2:])
            return
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "training" / "keeping"))
        from lora import load_student

        ask = load_student(Path(sys.argv[2]), Path(sys.argv[3]))
        files = sys.argv[4:]
    elif model in MODELS and len(sys.argv) >= 4:
        ask = MODELS[model](sys.argv[2])
        files = sys.argv[3:]
    else:
        sys.exit(__doc__)
    whole = os.environ.get("DECIDE_WHOLE") == "1"
    unit = "messages" if whole else "sentences"
    sys.stdout.reconfigure(encoding="utf-8")
    for file in files:
        keep, plain = keeping.messages(Path(file).read_text(encoding="utf-8"))
        read, asked, started = [], 0, time.perf_counter()
        for message in keep + plain:
            texts = [keeping.written(message)] if whole else keeping.pieces(message)
            scores = ask(texts) if texts else [0.0]
            asked += len(texts)
            read.append((max(scores), message.splitlines()[0], bool(keeping._CJK.search(message))))
        took = time.perf_counter() - started
        kept, ordinary = read[:len(keep)], read[len(keep):]
        print(f"\n{model} on {file}: {asked} {unit}, {1000 * took / max(asked, 1):.0f} ms each")
        for bar in BARS:
            said = [f"{sum(p >= bar for p, _, _ in rows)} of {len(rows)} {name} ("
                    f"{sum(p >= bar and zh for p, _, zh in rows)} of {sum(zh for _, _, zh in rows)} in Chinese)"
                    for name, rows in (("to keep", kept), ("ordinary", ordinary))]
            print(f"p >= {bar:.1f}  reminds for {said[0]}, and for {said[1]}")
        for title, rows in (("to keep, the least like it first", sorted(kept)),
                            ("ordinary, the most like one to keep first", sorted(ordinary, reverse=True))):
            print(f"\n{title}:")
            for p, first, _ in rows:
                print(f"  {p:.3f}  {first[:100]}")


if __name__ == "__main__":
    main()
