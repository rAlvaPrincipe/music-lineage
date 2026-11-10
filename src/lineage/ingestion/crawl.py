"""Crawl in ampiezza (BFS) di Wikipedia: si parte dai seed e si seguono i link verso altri artisti.

    python -m lineage.ingestion.crawl --seeds data/seeds.txt
    python -m lineage.ingestion.crawl --category "Category:English rock music groups"
    opzioni: --depth 2 (distanza massima dai seed)  --max-pages 3000

Si può interrompere (Ctrl+C) e rilanciare: riparte dalla coda salvata in data/crawl_state.json.
Per ricominciare da zero cancella crawl_state.json, pages.jsonl e passages.jsonl.

Output:
    data/pages.jsonl      una riga per artista
    data/passages.jsonl   una riga per paragrafo, con i link risolti (page_id, is_artist)
"""
import argparse
import json
import re

from ..config import PAGES, PASSAGES, STATE
from ..schema import Page
from . import wikipedia
from .parse import passages

# Regola sulla short description: "English rock band" è un artista, "1997 studio album by Radiohead" no.
ARTIST = re.compile(r"\b(band|musician|singer|songwriter|rapper|composer|guitarist|bassist|drummer|pianist|"
                    r"keyboardist|vocalist|saxophonist|trumpeter|violinist|conductor|DJ|record producer|"
                    r"orchestra|duo|trio|supergroup|musical group|girl group|boy band|vocal group|"
                    r"hip hop group|pop group|rock group)s?\b", re.IGNORECASE)
NOT_ARTIST = re.compile(r"\b(album|song|single|EP|soundtrack|record label|genre|festival)s?\b", re.IGNORECASE)


def is_artist(shortdesc: str) -> bool:
    return bool(ARTIST.search(shortdesc)) and not NOT_ARTIST.search(shortdesc)


def initial_state(seeds_file: str, category: str | None) -> dict:
    """La coda iniziale contiene i seed (da file o da una categoria), a distanza 0."""
    if category:
        titles = wikipedia.category_members(category)
    else:
        titles = [line.strip() for line in open(seeds_file, encoding="utf-8")
                  if line.strip() and not line.startswith("#")]
    seeds = list(dict.fromkeys(info["title"] for info in wikipedia.resolve(titles).values()))  # titoli canonici
    return {"queue": [[title, 0] for title in seeds], "seen": seeds}


def save(state: dict) -> None:
    """Scrive prima un file temporaneo e poi lo rinomina: se ci si interrompe a metà, il vecchio stato resta valido."""
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(STATE)


def crawl(state: dict, depth: int, max_pages: int) -> None:
    queue, seen = state["queue"], set(state["seen"])  # seen: titoli già messi in coda
    done = set()                                      # done: titoli già scaricati
    if PAGES.exists():
        done = {json.loads(line)["title"] for line in open(PAGES, encoding="utf-8")}
    known = {}  # titolo linkato -> pagina canonica (cache in memoria, evita richieste ripetute)

    while queue and len(done) < max_pages:
        title, distance = queue.pop(0)
        page = wikipedia.download(title) if title not in done else None
        shortdesc = (page["properties"] or {}).get("wikibase-shortdesc", "") if page else ""

        if page and is_artist(shortdesc):
            items = passages(page["text"], page["pageid"], page["title"])

            # Risolve i link (redirect, page_id, short description) e mette in coda gli artisti
            new_titles = list(dict.fromkeys(link.target for p in items for link in p.links if link.target not in known))
            known.update(wikipedia.resolve(new_titles))
            for p in items:
                for link in p.links:
                    if link.target in known:
                        info = known[link.target]
                        link.target, link.target_id = info["title"], info["page_id"]
                        link.is_artist = is_artist(info["shortdesc"])
                        if link.is_artist and distance < depth and link.target not in seen:
                            seen.add(link.target)
                            queue.append([link.target, distance + 1])

            with open(PASSAGES, "a", encoding="utf-8") as f:
                f.writelines(p.model_dump_json() + "\n" for p in items)
            with open(PAGES, "a", encoding="utf-8") as f:  # per ultima: segna la pagina come fatta
                url = "https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_")
                page_row = Page(page_id=page["pageid"], title=page["title"], url=url, shortdesc=shortdesc, depth=distance)
                f.write(page_row.model_dump_json() + "\n")
            done.add(page["title"])
            print(f"{len(done)}/{max_pages}  {page['title']}  (distanza {distance}, in coda {len(queue)})")

        state["queue"], state["seen"] = queue, sorted(seen)
        save(state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="data/seeds.txt", help="file con un titolo per riga")
    parser.add_argument("--category", help='al posto di --seeds, es. "Category:English rock music groups"')
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-pages", type=int, default=3000)
    args = parser.parse_args()

    PAGES.parent.mkdir(parents=True, exist_ok=True)
    if STATE.exists():
        print(f"Riprendo il crawl da {STATE}")
        state = json.loads(STATE.read_text())
    else:
        state = initial_state(args.seeds, args.category)
    crawl(state, args.depth, args.max_pages)


if __name__ == "__main__":
    main()
