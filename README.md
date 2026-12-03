# Music Lineage

A graph of influences between music artists, built from Wikipedia, and questions answered on it: the system of the
AI course, built in three lessons, one notebook each.

1. **Ingestion** (L1): the Wikipedia pages of 3000 artists, split into paragraphs.
2. **Information extraction** (L1): find "X was influenced by Y" in the paragraphs.
3. **Graph** (L1): artists, paragraphs and influences in Neo4j.
4. **RAG** (L2): answer questions with the paragraphs and the graph, comparing several retrievers.
5. **Agents** (L3): an LLM in a loop with tools (the graph, the text, Wikipedia, a skill), the graph as an MCP server,
   and a multi-agent system that adds to the graph the artist you are listening to.

## What you need

- Python 3.11 and Docker (for Neo4j).
- An LLM with an API compatible with OpenAI's: OpenAI, Azure AI Foundry, Ollama, ...
- A GPU (CUDA or Apple Silicon) is not required, but training and embeddings are much faster with it.

## Setup

From the project folder (all the commands of this README run from there):

```bash
python -m venv venv
source venv/bin/activate                # Windows: venv\Scripts\activate
pip install -e ".[all]"
python -m spacy download en_core_web_sm
cp .env.example .env                    # then fill it in, see below
docker compose up -d                    # Neo4j; browser on http://localhost:7474 (neo4j / lineage-password)
python -m lineage.kg.index              # the graph, from data/
```

`kg.index` also computes the embeddings of the 72,000 paragraphs: about 30 minutes on a Mac GPU, longer on a CPU.
With `--no-embeddings` it is much faster and enough for L1; `--only-embeddings` adds them later, before L2.

In `.env`:

| Variable | |
|---|---|
| `LLM_*` | the LLM you evaluate: the LLM extractors of L1, the RAG answers of L2, the agents of L3 |
| `GT_*` | a stronger LLM: it wrote the ground truth (already in `data/`) and judges the answers in L2 and L3. With only one LLM, copy the values of `LLM_*` |
| `AGENT_REASONING_EFFORT` | `none` for Azure's gpt-6 models, which accept tools in Chat Completions only without reasoning; empty for models without reasoning |
| `WIKI_USER_AGENT` | your contact (email or URL): Wikipedia allows 200 requests per minute with it, 10 without |
| `NEO4J_*`, `EMBED_MODEL` | leave them as they are |
| `SPOTIFY_*` | only for the live demo, at the end |

## What is already in `data/`

The results of all the lessons, except the models and the graph: you can start from any lesson without running
the slow steps again.

| | |
|---|---|
| `pages.jsonl`, `passages.jsonl` | the corpus: 3000 artists, 72,357 paragraphs |
| `extracted.jsonl` | the influences extracted by the pipeline of L1: the input of the graph |
| `ner/`, `linking/`, `relations/` | the test sets (`gold.jsonl`) and the predictions of every method (`pred_X.jsonl`) |
| `rag/` | the 200 questions, the paragraphs found by every retriever, the judged answers |
| `agents/` | the multi-agent system vs a single agent, and the relations proposed by the agents |

Not in the repo:

- **The models** (`data/models/`, too large for GitHub). L1 trains them: BERT for NER, the bi-encoder, the classifier
  of the relations (minutes with a GPU, longer without). The multi-agent system of L3 uses the classifier too. BLINK downloads its
  weights (2.5 GB) the first time.
- **The graph**: `python -m lineage.kg.index`, above.

## Notebooks

`notebooks/L1.ipynb`, `L2.ipynb` and `L3.ipynb` go through their steps one call at a time, with the input and output
of every method on one example. They call the same functions as the commands below and write the same files.
Kernel: the venv of the project.

Cells marked `# ⏱ BEFORE CLASS` are slow or call the LLM hundreds of times: their results are already in `data/`,
so you can skip them. The exception is the three training cells of L1: run them, since the models are not in the repo.

## The steps from the terminal

### 1. Ingestion

```bash
python -m lineage.ingestion.crawl       # --categories data/categories.txt  --depth 2  --max-pages 3000
```

The seeds are the artist pages of the Wikipedia categories in `data/categories.txt`, one per line
(e.g. `Category:English rock music groups`). From the seeds the crawl follows the links to other artists, breadth
first; a page is an artist if its short description says so (e.g. "English rock band"). The pages already downloaded
are not downloaded again: stop it with Ctrl+C and run it again, or add categories to extend the corpus.

`data/pages.jsonl`, one line per artist (`country` and `genres` from the infobox):

```json
{"page_id": 38252, "title": "Radiohead", "url": "https://en.wikipedia.org/wiki/Radiohead",
 "shortdesc": "English rock band", "depth": 0, "country": "United Kingdom",
 "genres": ["Art rock", "Alternative rock", "Electronica", "Experimental rock", "Art pop"]}
```

`data/passages.jsonl`, one line per paragraph, with its links to other pages:

```json
{"passage_id": "38252:72", "page_id": 38252, "title": "Radiohead", "section": "Legacy and influence",
 "text": "Their 90s albums ... influenced a generation of British acts, including Coldplay, ...",
 "links": [{"start": 105, "end": 113, "anchor": "Coldplay", "target": "Coldplay",
            "target_id": 155773, "is_artist": true}]}
```

### 2. Information extraction

Three phases, each with several methods to compare:

- **NER**: find artist names in a paragraph (rules, GLiNER, BERT, LLM).
- **Linking**: connect each name to its Wikipedia page (BLINK, bi-encoder, LLM).
- **Relations**: decide who influenced whom (rules, classifier, LLM, GoLLIE-style LLM, end-to-end LLM).

Each phase has the same scheme: `gold` builds the test set, `evaluate --model X` runs method X on it and prints a
table with all the methods evaluated so far (P/R/F1, seconds and LLM tokens per paragraph). `--llm <model>` tries
another LLM without changing `.env`.

```bash
# NER: the gold names are the Wikipedia links
python -m lineage.ie.ner.gold                              # test set from 500 test paragraphs
python -m lineage.ie.ner.bert                              # train BERT on 3000 train paragraphs
python -m lineage.ie.ner.evaluate --model rules            # also: gliner, bert, llm

# Linking: the gold pages are the link targets, hidden from the methods
python -m lineage.ie.linking.gold                          # test set from 500 test paragraphs
python -m lineage.ie.linking.biencoder                     # train the small bi-encoder on the train links
python -m lineage.ie.linking.evaluate --model blink        # also: biencoder, biencoder-zero-shot, llm

# Relations: the gold relations come from the strong LLM (GT_*)
python -m lineage.ie.relations.gold test                   # test set: 500 test paragraphs
python -m lineage.ie.relations.gold train                  # training set: 2000 train paragraphs
python -m lineage.ie.relations.gold audit                  # 50 paragraphs to check by hand
python -m lineage.ie.relations.classifier                  # train the classifier on the training set
python -m lineage.ie.relations.evaluate --model rules      # also: classifier, llm, gollie, end2end

# The best combination on the whole corpus -> data/extracted.jsonl
python -m lineage.ie.pipeline --ner links --relations classifier
```

Pages with `page_id % 10 < 3` are test pages, the others train pages: training never sees the test set.
The pipeline extracts relations only from the paragraphs with a word like "influenced" or "inspired"
(`pipeline.CUE`); with `--ner links` the names are the Wikipedia links, already linked to their page.

| Command | Output |
|---|---|
| `*.gold` | `data/{ner,linking,relations}/gold.jsonl` |
| `relations.gold train` | `data/relations/train.jsonl` |
| `relations.gold audit` | `data/relations/audit.csv` (fill the `ok` column) |
| `*.evaluate --model X` | `data/{ner,linking,relations}/pred_X.jsonl` + table on screen |
| `ner.bert`, `linking.biencoder`, `relations.classifier` | `data/models/ner/`, `biencoder/`, `classifier/` |
| `pipeline` | `data/extracted.jsonl` |

`data/extracted.jsonl`, one line per paragraph: the artists it mentions and the influences it states
(`head` was influenced by `tail`, as page ids):

```json
{"passage_id": "38252:72", "artists": [38252, 155773],
 "triples": [{"head": 155773, "tail": 38252, "relation": "influenced_by",
              "evidence": "Their 90s albums ... influenced a generation of British acts, including Coldplay, ..."}]}
```

### 3. Graph

`python -m lineage.kg.index` deletes the graph and rebuilds it from the corpus and `data/extracted.jsonl`
(see Setup for `--no-embeddings` and `--only-embeddings`).

```
(:Artist {page_id, name, shortdesc, country})
(:Genre {name})                                       from the infobox, e.g. "Art rock"
(:Chunk {id, title, section, text, embedding})        a paragraph
(:Artist)-[:HAS_GENRE]->(:Genre)
(:Chunk)-[:FROM]->(:Artist)                           the paragraph is on the artist's page
(:Chunk)-[:MENTIONS]->(:Artist)                       the paragraph mentions the artist
(:Artist)-[:INFLUENCED_BY {evidence, chunks}]->(:Artist)
```

Indexes: full-text (BM25) on paragraphs and artist names, vector (cosine) on the paragraph embeddings
(`EMBED_MODEL`, `Qwen/Qwen3-Embedding-0.6B`).

### 4. RAG

```bash
python -m lineage.rag.gold                                # 200 questions -> data/rag/questions.jsonl
python -m lineage.rag.evaluate retrieve --retriever bm25  # the paragraphs found -> data/rag/retrieved_bm25.jsonl
python -m lineage.rag.evaluate answer --retriever bm25    # LLM answer + judge -> data/rag/answers_bm25.jsonl
python -m lineage.rag.evaluate answer --retriever none    # the LLM alone, without context
python -m lineage.rag.evaluate report                     # the tables of the evaluations already run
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

Metrics: Hit, P, R, MRR and nDCG on the first 10 paragraphs; for the answers P/R/F1 on the artists named, ROUGE-L,
BERTScore and an LLM judge (correctness, faithfulness, relevance, 1-5), also by question type.
`evaluate.fusion_report` compares two retrievers and their fusion: complementarity, the RRF weight chosen by
cross-validation, a paired randomization test.

### 5. Agents

```bash
python -m lineage.agents.rag                              # agentic RAG on the questions of 4 -> data/rag/answers_agent.jsonl
python -m lineage.agents.extract                          # relations by an agent, without and with the skill
python -m lineage.agents.mas "Kraftwerk" "The Model"      # the multi-agent system on one song
python -m lineage.agents.mas --compare                    # multi-agent system vs a single agent, on 20 songs
python -m lineage.tools.mcp_server                        # the graph as an MCP server (stdio)
```

The multi-agent system writes the new artist to the graph: `lineage.agents.mas.forget("Kraftwerk")` removes it.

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
| `agents/mas.py` | linker → reader → classifier and agent in parallel → verifier → human review → writer → playlist "Roots of X" |

To try the MCP server in the browser: `npx @modelcontextprotocol/inspector python -m lineage.tools.mcp_server`
(with the venv active).

## Live demo with Spotify

`demo/spotify/live.ipynb`: the song you play on Spotify starts the multi-agent system, and the playlist "Roots of X"
is saved to your account. Once:

1. `pip install -e ".[spotify]"`.
2. On https://developer.spotify.com/dashboard, with a Premium account (required for apps in Development Mode):
   *Create app*, any name and description, Redirect URI `http://127.0.0.1:8888/callback` (Spotify does not accept
   `localhost`), API: *Web API*.
3. Copy *Client ID* and *Client secret* to `.env`: `SPOTIFY_CLIENT_ID`, `SPOTIFY_CLIENT_SECRET`.
4. Open the notebook: the first cell opens the browser to log in; then the token stays in `demo/spotify/.cache`
   (do not share it).

In Development Mode up to 5 Spotify accounts can use the app: add the others under *User Management*.
