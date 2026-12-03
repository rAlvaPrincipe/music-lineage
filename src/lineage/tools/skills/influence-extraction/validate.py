"""Checks the relations extracted from a paragraph. Reads JSON from standard input, prints one line per relation.

    {"text": ..., "subject": ..., "relations": [{"influenced": ..., "influencer": ..., "evidence": ...}]}
"""
import json
import re
import sys

CUE = re.compile(r"influenc|inspir|cited|idol|admir|hero|indebted|tribute|homage", re.IGNORECASE)

data = json.load(sys.stdin)
text = " ".join(data["text"].split())
for r in data["relations"]:
    evidence = " ".join(r["evidence"].split())
    problems = []
    if evidence not in text:
        problems.append("the evidence is not copied exactly from the text")
    if r["influenced"] == r["influencer"]:
        problems.append("an artist cannot influence itself")
    for role in ("influenced", "influencer"):
        name = re.sub(r"\s*\(.*\)$", "", r[role])  # "Nirvana (band)" -> "Nirvana"
        if r[role] != data["subject"] and name.lower() not in evidence.lower():  # the subject can be "they"
            problems.append(f"the {role} ({r[role]}) is not named in the evidence")
    if not CUE.search(evidence):
        problems.append("no word of influence in the evidence: is it a comparison, a collaboration, a cover?")
    print(f"{r['influenced']} was influenced by {r['influencer']}: " + ("; ".join(problems) or "OK"))
