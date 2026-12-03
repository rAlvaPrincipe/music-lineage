# Music Lineage

A graph of influences between music artists, built from Wikipedia, and questions answered on it:

1. **Ingestion**: download artist pages and split them into paragraphs.
2. **Information extraction (IE)**: find "X was influenced by Y" in the paragraphs.
3. **Graph**: load artists, paragraphs and influences into Neo4j.
4. **RAG**: answer questions with the paragraphs and the graph, comparing several retrievers.
5. **Agents**: an LLM in a loop with tools (the graph, the text, Wikipedia, a skill), the graph as an MCP server, and a
   multi-agent system that adds to the graph the artist you are listening to.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"                 # core + IE models + embeddings + agents
python -m spacy download en_core_web_sm
cp .env.example .env
```

In `.env`, set `WIKI_USER_AGENT` with a contact (email or URL).
Without a contact Wikipedia allows 10 requests per minute, with one 200.

## Notebook

`notebooks/L1.ipynb` (steps 1-3), `notebooks/L2.ipynb` (step 4) and `notebooks/L3.ipynb` (step 5) go through the steps below one call at a time
and show the input and output of every method on one example paragraph or question. They call the same functions
as the scripts and write the same files, so training and evaluation can be run from there too.
Kernel: the project's venv.

## 1. Ingestion

```bash
python -m lineage.ingestion.crawl
```

Options: `--categories` (default `data/categories.txt`), `--depth` (max distance from the seeds, default 2),
`--max-pages` (total pages in `data/`, default 3000).

The seeds are the artist pages of the Wikipedia categories listed in `data/categories.txt`, one per line
(e.g. `Category:English rock music groups`; direct members only, not subcategories).
The crawl is breadth-first: from the seed pages it follows links to other artists.
A page counts as an artist if its short description says so (e.g. "English rock band").

Pages already downloaded, also in previous runs, are not downloaded again: their links are read from `data/passages.jsonl` and the crawl goes on.
So you can stop it with Ctrl+C and run the same command again, or run it later with new categories: new pages are added to the same files.
To start from scratch, delete `data/pages.jsonl` and `data/passages.jsonl`.

### Output

`data/pages.jsonl`, one line per artist:

```json
{"page_id": 38252, "title": "Radiohead", "url": "https://en.wikipedia.org/wiki/Radiohead",
 "shortdesc": "English rock band", "depth": 0, "country": "United Kingdom",
 "genres": ["Art rock", "Alternative rock", "Electronica", "Experimental rock", "Art pop"]}
```

`country` and `genres` come from the infobox. The country is the last part of "Origin" (or of the birthplace, for musicians without it); England, Scotland, U.K. etc. all become United Kingdom.

`data/passages.jsonl`, one line per paragraph, with its links to other pages:

```json
{"passage_id": "38252:72", "page_id": 38252, "title": "Radiohead", "section": "Legacy and influence",
 "text": "Their 90s albums ... influenced a generation of British acts, including Coldplay, ...",
 "links": [{"start": 105, "end": 113, "anchor": "Coldplay", "target": "Coldplay",
            "target_id": 155773, "is_artist": true}]}
```

## 2. Information extraction

Three phases, each with several methods to compare:

- **NER**: find artist names in a paragraph (rules, GLiNER, BERT, LLM).
- **Linking**: connect each name to its Wikipedia page (BLINK, bi-encoder, LLM).
- **Relations**: decide who influenced whom (rules, classifier, LLM, GoLLIE-style LLM, end-to-end LLM).

The LLM methods use `LLM_*` in `.env`; the ground truth of the relations uses a stronger LLM, `GT_*`.

### Quick path: just build the graph

```bash
# NER and linking from the Wikipedia links, relations with spaCy rules: no LLM, no training
python -m lineage.ie.pipeline --relations rules
```

Defaults are `--ner links --linking biencoder-zero-shot --relations classifier` (the classifier must be trained first).
With `--ner links` the linking is skipped: the links already point to a page.
Relations are extracted only from the paragraphs with a word like "influenced" or "inspired" (`pipeline.CUE`).

### Comparing methods

Each phase has the same scheme: `gold` builds the test set, `evaluate --model X` runs method X on it
and prints a table with all the methods evaluated so far (P/R/F1, seconds and LLM tokens per paragraph).
Add `--llm <model>` to try another LLM without changing `.env`.

```bash
# NER: the gold names are the Wikipedia links
python -m lineage.ie.ner.gold                              # test set from 500 test paragraphs
python -m lineage.ie.ner.bert                              # train BERT on 3000 train paragraphs
python -m lineage.ie.ner.evaluate --model rules            # also: gliner, bert, llm

# Linking: the gold pages are the link targets, hidden from the methods
python -m lineage.ie.linking.gold                          # test set from 500 test paragraphs
python -m lineage.ie.linking.biencoder                     # train the small bi-encoder on the train links
python -m lineage.ie.linking.evaluate --model blink        # also: biencoder, biencoder-zero-shot, llm

# Relations: the gold relations come from the strong LLM (GT_* in .env)
python -m lineage.ie.relations.gold test                   # test set: 500 test paragraphs
python -m lineage.ie.relations.gold train                  # training set: 2000 train paragraphs
python -m lineage.ie.relations.gold audit                  # 50 paragraphs to check by hand
python -m lineage.ie.relations.classifier                  # train the classifier on the training set
python -m lineage.ie.relations.evaluate --model rules      # also: classifier, llm, gollie, end2end

# Then run the best combination on the whole corpus
python -m lineage.ie.pipeline --ner links --relations classifier
```

Pages with `page_id % 10 < 3` are test pages, the others train pages: training never sees the test set.
`relations.gold` can be stopped and resumed: it skips the paragraphs already annotated.

### Output

| Step | Output |
|---|---|
| `*.gold` | `data/{ner,linking,relations}/gold.jsonl` |
| `relations.gold train` | `data/relations/train.jsonl` |
| `relations.gold audit` | `data/relations/audit.csv` (fill the `ok` column) |
| `*.evaluate --model X` | `data/{ner,linking,relations}/pred_X.jsonl` + table on screen |
| `ner.bert` | `data/models/ner/` |
| `linking.biencoder` | `data/models/biencoder/` |
| `relations.classifier` | `data/models/classifier/` |
| `linking.evaluate --model blink` | `data/models/blink/` (downloaded weights, 2.5 GB) |
| `pipeline` | `data/extracted.jsonl` |

`data/extracted.jsonl`, one line per paragraph: the artists it mentions and the influences it states
(`head` was influenced by `tail`, as page ids):

```json
{"passage_id": "38252:72", "artists": [38252, 155773],
 "triples": [{"head": 155773, "tail": 38252, "relation": "influenced_by",
              "evidence": "Their 90s albums ... influenced a generation of British acts, including Coldplay, ..."}]}
```

## 3. Graph

```bash
docker compose up -d                # start Neo4j (browser on http://localhost:7474)
python -m lineage.kg.index          # rebuild the graph from data/
```

Each run deletes the graph and rebuilds it from the corpus and `data/extracted.jsonl`.
With `--no-embeddings` it skips the paragraph embeddings (much faster; not needed until the RAG part);
`--only-embeddings` adds them later to the graph already built (about 30 minutes on a Mac GPU).
The embedding model is `EMBED_MODEL` in `.env` (default `Qwen/Qwen3-Embedding-0.6B`).

The graph:

```
(:Artist {page_id, name, shortdesc, country})
(:Genre {name})                                       from the infobox, e.g. "Art rock"
(:Chunk {id, title, section, text, embedding})        a paragraph
(:Artist)-[:HAS_GENRE]->(:Genre)
(:Chunk)-[:FROM]->(:Artist)                           the paragraph is on the artist's page
(:Chunk)-[:MENTIONS]->(:Artist)                       the paragraph mentions the artist
(:Artist)-[:INFLUENCED_BY {evidence, chunks}]->(:Artist)
```

Indexes: full-text (BM25) on paragraphs and artist names, vector (cosine) on paragraph embeddings.

## 4. RAG

```bash
python -m lineage.rag.gold                                        # 200 questions -> data/rag/questions.jsonl
python -m lineage.rag.evaluate retrieve --retriever bm25          # also: dense, dense-hyde, dense-filter, hybrid,
                                                                  #   hybrid-rerank, graph, text2cypher, dense-graph,
                                                                  #   graph+dense
python -m lineage.rag.evaluate answer --retriever bm25            # LLM answer + LLM judge; --retriever none: LLM alone
python -m lineage.rag.evaluate report                             # the tables of the evaluations already run
```

The questions are of five types, 40 each: single-hop ("Who influenced X?"), inverse ("Which artists did X
influence?"), multi-hop ("Which artist was influenced by Z and in turn influenced X?"), aggregation ("Which artists
from the United Kingdom influenced X?") and text (facts that are not in the graph, written by the strong LLM from a
paragraph). The first four come from the relations GT, not from the graph, so the graph is not evaluated on itself.

| Retriever | |
|---|---|
| `bm25` | the words of the question, full-text index of Neo4j |
| `dense` | the meaning of the question, vector index of Neo4j |
| `dense-hyde` | dense, searching with a hypothetical answer written by the LLM |
| `dense-filter` | dense, only among the paragraphs that mention the artists of the question |
| `hybrid` | bm25 + dense, Reciprocal Rank Fusion |
| `hybrid-rerank` | hybrid, reordered by a cross-encoder |
| `graph` | the artists of the question and their `INFLUENCED_BY` edges, with the evidence |
| `text2cypher` | a Cypher query written by the LLM |
| `dense-graph` | dense + graph, Reciprocal Rank Fusion of their paragraphs (for the graph, the sources of its edges) |
| `graph+dense` | the facts of the graph, then the paragraphs of dense: two contexts, one after the other |

Metrics: Hit, P, R, MRR and nDCG on the first 10 paragraphs; for the answers P/R/F1 on the artists named,
ROUGE-L, BERTScore and an LLM judge (correctness, faithfulness, relevance, 1-5). The tables also break them down
by question type. `evaluate.fusion_report` compares two retrievers and their fusion on the saved rankings:
complementarity, the RRF weight chosen by cross-validation, a paired randomization test. Output: `data/rag/questions.jsonl`, `data/rag/retrieved_X.jsonl`, `data/rag/answers_X.jsonl`.

## 5. Agents

```bash
python -m lineage.agents.rag                             # agentic RAG on the questions of 4 -> data/rag/answers_agent.jsonl
python -m lineage.agents.extract                         # relations with an agent, without and with the skill
python -m lineage.agents.mas "Kraftwerk" "The Model"     # the multi-agent system on one song (it writes to the graph)
python -m lineage.agents.mas --compare                   # multi-agent system vs a single agent, on 20 songs
python -m lineage.tools.mcp_server                       # the graph as an MCP server (stdio)
```

The agents use the LLM of `LLM_*` in `.env`, with `AGENT_REASONING_EFFORT`: `none` for Azure's gpt-6 models, which
accept tools in the Chat Completions API only without reasoning; empty for models without reasoning.

| Module | |
|---|---|
| `tools/kg.py` | the graph as tools: `search_artist`, `get_influences`, `influence_path`, `propose_relations` (a queue, `data/agents/proposals.jsonl`) |
| `tools/text.py` | `search_paragraphs` (the paragraphs), `search_wikipedia`, `read_wikipedia` |
| `tools/skills/` | the skill `influence-extraction`: `SKILL.md` and `validate.py` (the open Agent Skills format) |
| `tools/mcp_server.py` | the tools of `kg.py` as an MCP server |
| `agents/loop.py` | the agent loop from scratch, on the API of the LLM |
| `agents/__init__.py` | the same loop in LangGraph (`build_agent`) |
| `agents/rag.py` | agentic RAG: one more row in the tables of 4 |
| `agents/extract.py` | an extractor of relations made with an agent, with and without the skill |
| `agents/mas.py` | linker → classifier and agent in parallel → verifier → human review → writer → playlist "Roots of X" |

To try the MCP server in the browser: `npx @modelcontextprotocol/inspector python -m lineage.tools.mcp_server`
(from the project folder, with the venv active).

## Live demo with Spotify

`demo/spotify/live.ipynb`: the song you play on Spotify starts the multi-agent system, and the playlist "Roots of X"
is saved to your account. Only `demo/spotify/` knows Spotify. Once:

1. `pip install -e ".[spotify]"`.
2. On https://developer.spotify.com/dashboard, with a Premium account (required for apps in Development Mode):
   *Create app*, any name and description, Redirect URI `http://127.0.0.1:8888/callback` (Spotify does not accept
   `localhost`), API: *Web API*.
3. Copy *Client ID* and *Client secret* to `.env`: `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`.
4. Open the notebook: the first cell opens the browser to log in; then the token stays in `demo/spotify/.cache`
   (do not share it).

In Development Mode up to 5 Spotify accounts can use the app: add the others under *User Management*.
