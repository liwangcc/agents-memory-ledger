"""ask.py <definition.json> <out.txt> <easy|hard>: what one agent is given: the tool as a model sees it and the conversations."""
import json, random, sys
from cases import CASES as EASY
from hard import HARD
CASES = {"easy": EASY, "hard": HARD}
rows = list(CASES[sys.argv[3]]); random.Random(1).shuffle(rows)
text = ["You are the assistant in each conversation below. They are separate conversations with different people. In each, the "
        "memory tool has already put one stored fact into the context, and then the person writes. Decide what you would do with "
        "the tool and give the exact arguments of your fact_store call.\n\nThe tool, as you see it:\n" + open(sys.argv[1], encoding="utf-8").read()]
for n, c in enumerate(rows, 1):
    text.append(f"### {c['id']}\nRecalled: #{n + 40} [rev {n % 5 + 1}] {c['fact']}\nPerson: {c['says']}")
text.append("Answer with a JSON object that maps each conversation's id to the list of its calls (an empty list if you would make none), e.g. "
            '{"z01": [{"action": "...", ...}]}.')
open(sys.argv[2], "w", encoding="utf-8", newline="\n").write("\n\n".join(text))
