# Music Lineage

A graph of influences between music artists, built from Wikipedia.
This part is the **ingestion**: it downloads artist pages and splits them into paragraphs.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

In `.env`, set `WIKI_USER_AGENT` with a contact (email or URL).
Without a contact Wikipedia allows 10 requests per minute, with one 200.

## Usage

```bash
# seeds from a file (one Wikipedia title per line)
python -m lineage.ingestion.crawl --seeds data/seeds.txt

# or seeds from a category
python -m lineage.ingestion.crawl --category "Category:English rock music groups"
```

Options: `--depth` (max distance from the seeds, default 2), `--max-pages` (total pages in `data/`, default 3000).

The crawl is breadth-first: from the seed pages it follows links to other artists.
A page counts as an artist if its short description says so (e.g. "English rock band").

Pages already downloaded, also in previous runs, are not downloaded again: their links are read from `data/passages.jsonl` and the crawl goes on.
So you can stop it with Ctrl+C and run the same command again, or run it later with new seeds: new pages are added to the same files.
To start from scratch, delete `data/pages.jsonl` and `data/passages.jsonl`.

## Output

`data/pages.jsonl`, one line per artist:

```json
{"page_id": 38252, "title": "Radiohead", "url": "https://en.wikipedia.org/wiki/Radiohead",
 "shortdesc": "English rock band", "depth": 0}
```

`data/passages.jsonl`, one line per paragraph, with its links to other pages:

```json
{"passage_id": "38252:72", "page_id": 38252, "title": "Radiohead", "section": "Legacy and influence",
 "text": "Their 90s albums ... influenced a generation of British acts, including Coldplay, ...",
 "links": [{"start": 105, "end": 113, "anchor": "Coldplay", "target": "Coldplay",
            "target_id": 155773, "is_artist": true}]}
```
