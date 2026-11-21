"""Crawl in ampiezza (BFS) di Wikipedia: dai seed si seguono i link verso altri artisti.

    python -m lineage.ingestion.crawl --seeds data/seeds.txt
    python -m lineage.ingestion.crawl --category "Category:English rock music groups"
    opzioni: --depth 2 (distanza massima dai seed)  --max-pages 3000 (pagine totali in data/)

Ogni esecuzione parte dai seed indicati. Le pagine già scaricate, anche in esecuzioni precedenti,
non vengono riscaricate: i loro link si leggono da data/passages.jsonl e la visita prosegue.
Quindi, dopo un'interruzione (Ctrl+C), basta rilanciare lo stesso comando.

Output:
    data/pages.jsonl      una riga per artista, con nazione e generi dall'infobox
    data/passages.jsonl   una riga per paragrafo, con i link risolti (page_id, is_artist)
"""
import argparse
import json
import re
from collections import deque

from ..config import PAGES, PASSAGES
from ..schema import Page
from . import wikipedia
from .parse import infobox, passages

# Regola sulla short description: "English rock band" è un artista, "1997 studio album by Radiohead" no.
ARTIST = re.compile(r"\b(band|musician|singer|songwriter|rapper|composer|guitarist|bassist|drummer|pianist|"
                    r"keyboardist|vocalist|saxophonist|trumpeter|violinist|conductor|DJ|record producer|"
                    r"orchestra|duo|trio|supergroup|musical group|girl group|boy band|vocal group|"
                    r"hip hop group|pop group|rock group)s?\b", re.IGNORECASE)
NOT_ARTIST = re.compile(r"\b(album|song|single|EP|soundtrack|record label|genre|festival)s?\b", re.IGNORECASE)


def is_artist(shortdesc: str) -> bool:
    return bool(ARTIST.search(shortdesc)) and not NOT_ARTIST.search(shortdesc)


def load_saved() -> dict[int, list[tuple[int, str]]]:
    """Pagine già scaricate -> artisti che linkano, come (page_id, titolo)."""
    artist_links = {}
    if not PAGES.exists():
        return artist_links
    for line in open(PAGES, encoding="utf-8"):
        artist_links[json.loads(line)["page_id"]] = []

    # Se un'esecuzione si è interrotta tra la scrittura dei paragrafi e quella della pagina,
    # restano paragrafi senza pagina: li scartiamo (la pagina verrà riscaricata).
    lines = open(PASSAGES, encoding="utf-8").readlines()
    kept = []
    for line in lines:
        passage = json.loads(line)
        if passage["page_id"] in artist_links:
            kept.append(line)
            artist_links[passage["page_id"]] += [(link["target_id"], link["target"])
                                                 for link in passage["links"] if link["is_artist"]]
    if len(kept) < len(lines):
        tmp = PASSAGES.with_suffix(".tmp")  # file temporaneo + rename: un'interruzione qui non perde dati
        tmp.write_text("".join(kept), encoding="utf-8")
        tmp.replace(PASSAGES)
    return artist_links


def read_seeds(seeds_file: str, category: str | None) -> list[tuple[int, str]]:
    """I seed come (page_id, titolo), solo quelli che sono artisti."""
    if category:
        titles = wikipedia.category_members(category)
    else:
        titles = [line.strip() for line in open(seeds_file, encoding="utf-8")
                  if line.strip() and not line.startswith("#")]
    pages = wikipedia.resolve(titles).values()
    seeds = [(page["page_id"], page["title"]) for page in pages if is_artist(page["shortdesc"])]
    print(f"Seed: {len(seeds)} artisti su {len(titles)} titoli")
    return seeds


def resolve_links(items: list, known: dict) -> None:
    """Completa i link con pagina canonica (dopo i redirect), page_id e is_artist."""
    new_titles = list(dict.fromkeys(link.target for p in items for link in p.links if link.target not in known))
    known.update(wikipedia.resolve(new_titles))
    for p in items:
        for link in p.links:
            if link.target in known:
                info = known[link.target]
                link.target, link.target_id = info["title"], info["page_id"]
                link.is_artist = is_artist(info["shortdesc"])


def resolve_genres(titles: list[str], known: dict) -> list[str]:
    """I generi con il titolo canonico ("Hip hop music" -> "Hip-hop"): così ogni genere è un nodo solo."""
    known.update(wikipedia.resolve([t for t in titles if t not in known]))
    return list(dict.fromkeys(known[t]["title"] for t in titles if t in known))  # senza doppioni


def save(page: dict, items: list, distance: int, country: str, genres: list[str]) -> None:
    """Prima i paragrafi, poi la pagina: una pagina presente in pages.jsonl è completa."""
    with open(PASSAGES, "a", encoding="utf-8") as f:
        f.writelines(p.model_dump_json() + "\n" for p in items)
    shortdesc = (page["properties"] or {}).get("wikibase-shortdesc", "")
    row = Page(page_id=page["pageid"], title=page["title"], shortdesc=shortdesc, depth=distance,
               url="https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_"), country=country, genres=genres)
    with open(PAGES, "a", encoding="utf-8") as f:
        f.write(row.model_dump_json() + "\n")


def crawl(seeds: list[tuple[int, str]], depth: int, max_pages: int) -> None:
    artist_links = load_saved()  # le pagine scaricate finora: page_id -> artisti linkati
    print(f"Pagine già scaricate: {len(artist_links)}")
    known = {}                   # titolo linkato -> pagina canonica (evita richieste ripetute)

    queue = deque()              # coda della BFS: (page_id, titolo, distanza dai seed)
    queued = set()               # page_id già messi in coda in questa esecuzione
    for page_id, title in seeds:
        if page_id not in queued:
            queued.add(page_id)
            queue.append((page_id, title, 0))

    while queue and len(artist_links) < max_pages:
        page_id, title, distance = queue.popleft()

        if page_id not in artist_links:  # pagina nuova: la scarichiamo
            page = wikipedia.download(page_id)
            if page is None:
                continue
            items = passages(page["text"], page_id, page["title"])
            resolve_links(items, known)
            country, genres = infobox(page["text"])
            save(page, items, distance, country, resolve_genres(genres, known))
            artist_links[page_id] = [(link.target_id, link.target)
                                     for p in items for link in p.links if link.is_artist]
            print(f"{len(artist_links)}/{max_pages}  {title}  (distanza {distance}, in coda {len(queue)})")

        # Nuova o già scaricata, la pagina si espande allo stesso modo
        if distance < depth:
            for target_id, target_title in artist_links[page_id]:
                if target_id not in queued:
                    queued.add(target_id)
                    queue.append((target_id, target_title, distance + 1))

    print(f"Fine: {len(artist_links)} pagine in {PAGES}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", default="data/seeds.txt", help="file con un titolo per riga")
    parser.add_argument("--category", help='al posto di --seeds, es. "Category:English rock music groups"')
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-pages", type=int, default=3000)
    args = parser.parse_args()

    PAGES.parent.mkdir(parents=True, exist_ok=True)
    crawl(read_seeds(args.seeds, args.category), args.depth, args.max_pages)


if __name__ == "__main__":
    main()
