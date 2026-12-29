"""Which words of a fact's title and keywords are names: what a message has to say for the fact to be read with that part of it (the user's rule of 2026-12-28).
A name counts however many facts carry it: a6000, 3080, codex, the name of a machine, a tool, a project. A word that anybody uses does not count by itself: 应该, 需要, 按照, should.
Told apart by the judge's own vocabulary: an ordinary word is one piece of it, a name is several (应该 1, 折页 2, a6000 5). No list of words is kept but the few characters that only join others."""
import re

LATIN, HAN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.+#/-]*[A-Za-z0-9+#]|[A-Za-z0-9]"), re.compile(r"[\u3400-\u9fff]+")
JOINS = frozenset("的了在从到把被和与跟是不没也就都要会能这那哪个几各每再又还吗呢吧啊着过得地按给让对向由或且及其之于以上下里很更最只已先后时有无为做用找看一二两三四五六七八九十完掉太变慢快停坏旧整待")  # a name of Chinese characters does not run over one of these
QUANTITY, NUMBER = re.compile(r"\d+(?:\.\d+)?[a-z]{0,3}"), re.compile(r"\d{3,5}")
MANY = re.compile(r"[元块字条个页行秒分天年月日号人次倍度点米克件张份种句词位]|\s[元块字条页行秒米克件张份次倍度]")  # after a number: how many, not which


class Names:
    def __init__(self, encode):
        """*encode*(text) -> the spans [(start, end), ...] of the pieces of the judge's vocabulary."""
        self.encode, self.known = encode, {}

    def ordinary(self, word):
        if word not in self.known: self.known[word] = any(len(self.encode(v)) == 1 for v in (word, word.lower(), " " + word, " " + word.lower()))
        return self.known[word]

    def latin(self, text):
        """The names in a Latin script and the numbers that are names, in small letters: a compound (lab-a6000-48G) and each of its parts."""
        out, han = set(), bool(HAN.search(text))
        for m in LATIN.finditer(text):
            opens = not re.search(r"[^\s\"'(\[]", text[:m.start()]) or re.search(r"[.!?:。！？：]\s*[\"'(]?$", text[:m.start()]) is not None  # a capital here says nothing
            for word in {m.group(), *re.split(r"[_.+#/-]+", m.group())}:
                low = word.lower()
                if len(low) < 2: continue
                if QUANTITY.fullmatch(low):  # 30s, 10gb, 2026, 500 are how much and when; 3080 is a name
                    if NUMBER.fullmatch(low) and not re.fullmatch(r"(?:19|20)\d\d|\d+00|0\d+", low) and not MANY.match(text, m.end()): out.add(low)
                elif re.search(r"\d", low): out.update([low] * (len(low) > 2 and any(c.isalpha() for c in low) and re.fullmatch(r"[\d._/-]+", low) is None))
                elif not re.fullmatch(r"[a-z]+", low): out.add(low)  # a compound: config.yaml, read-only
                elif len(self.encode(word)) > 1 and (han or not self.ordinary(word)) or word[0].isupper() and (han or not opens) and len(low) > 2: out.add(low)
        return out

    def han(self, text):
        """Runs of two to four Chinese characters that the vocabulary has no word for."""
        alone = [False] * len(text)
        for a, b in self.encode(text):
            if b - a == 1: alone[a] = True
        out = set(); run = ""
        for i, c in enumerate(text + " "):
            if i < len(text) and alone[i] and HAN.match(c) and c not in JOINS: run += c; continue
            if 2 <= len(run) <= 4: out.add(run)
            run = ""
        return out

    def of_fact(self, title, keywords):
        """{name} of a fact, and what of its keywords says something only as a whole: a phrase of more than one word."""
        names, phrases = set(), set()
        for text in (title, *keywords):
            text = " ".join((text or "").split())
            if not text: continue
            names |= self.latin(text) | self.han(text)
            if len(self.encode(text)) > 1 and len(text) > 3: phrases.add(text.casefold())
        return names, phrases - names


def stands(name, low):
    """Whether *name* stands in the text *low* (small letters): Chinese as it is, anything else as a word or a part of a compound of its own, a number not as an amount."""
    if HAN.search(name): return name in low
    return any(not (name.isdigit() and MANY.match(low, m.end())) for m in re.finditer(rf"(?<![a-z0-9]){re.escape(name)}(?![a-z0-9])", low))
