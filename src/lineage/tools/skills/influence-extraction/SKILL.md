---
name: influence-extraction
description: Guidelines and a validation script to extract "X was influenced by Y" relations between musical artists from a text. Load it before extracting or proposing influences.
---

# Influence extraction

## What counts

A relation INFLUENCED_BY(influenced, influencer) holds when the text states, or reports someone stating, that the
music, style or career of one artist (influenced) was shaped by another artist (influencer).

It counts: "X was influenced by Y", "X was inspired by Y", "X cited Y as an influence", "Y's influence on X",
"X's influences include Y", "Y was an inspiration for X", "X grew up idolising Y".

It does not count:
- comparisons or similarity: "X sounds like Y", "X has been compared to Y";
- covers, samples or tributes without an explicit influence: "X covered a song by Y";
- collaborations, tours, shared members, producers or labels: "X toured with Y";
- influences of or on genres, scenes, films, books, or people who are not musical artists;
- negated or hypothetical claims: "X denied being influenced by Y".

## Direction

The influenced artist receives the influence, the influencer gives it. It is the most frequent error: read every
relation as "<influenced> was influenced by <influencer>" and check it against the sentence.

| Sentence | influenced | influencer |
|---|---|---|
| Muse were inspired by Radiohead. | Muse | Radiohead |
| Radiohead influenced Muse. | Muse | Radiohead |
| Artists influenced by Radiohead include Muse. | Muse | Radiohead |
| (page of Radiohead) The band cited R.E.M. as an influence. | Radiohead | R.E.M. |

Pronouns and phrases like "the band" refer to the subject of the page, unless the text says otherwise.
One relation per (influenced, influencer) pair. The evidence is the sentence that states it, copied exactly.

## Validate

Before recording or proposing the relations, validate all of them at once: run the script `validate.py` of this
skill (run_script). Its input is JSON:

    {"text": "<the paragraph>", "subject": "<subject of the page>",
     "relations": [{"influenced": "<name>", "influencer": "<name>", "evidence": "<sentence>"}]}

It prints one line per relation: OK, or the problems found. Fix them, or drop the relation.
