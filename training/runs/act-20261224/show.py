import json, sys
for l in open(sys.argv[1], encoding="utf-8"):
    r = json.loads(l); print(r["id"]); g = json.loads(r["text"][r["text"].index("{"):r["text"].rindex("}") + 1])
    for c in g["calls"]: print("   ", c["tool"], "|", c["input"][:260].replace("\n", " / "))
    if g.get("reply"): print("    reply:", g["reply"][:120])
