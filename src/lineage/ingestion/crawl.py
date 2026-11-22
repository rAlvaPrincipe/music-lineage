"""Breadth-first crawl (BFS) of Wikipedia: from the seeds it follows the links to other artists.

    python -m lineage.ingestion.crawl
    options: --categories data/categories.txt  --depth 2 (max distance from the seeds)  --max-pages 3000 (total pages in data/)

The seeds are the pages of the Wikipedia categories listed in data/categories.txt, one per line.
Every run starts from the seeds. Pages already downloaded, also in previous runs,
are not downloaded again: their links are read from data/passages.jsonl and the visit goes on.
So, after an interruption (Ctrl+C), just run the same command again.

Output:
    data/pages.jsonl      one line per artist, with country and genres from the infobox
    data/passages.jsonl   one line per paragraph, with the resolved links (page_id, is_artist)
"""
import argparse
import json
import re
from collections import deque

from ..config import PAGES, PASSAGES
from ..schema import Page
from . import wikipedia
from .parse import infobox, passages

# Rule on the short description: "English rock band" is an artist, "1997 studio album by Radiohead" is not.
ARTIST = re.compile(r"\b(band|musician|singer|songwriter|rapper|composer|guitarist|bassist|drummer|pianist|"
                    r"keyboardist|vocalist|saxophonist|trumpeter|violinist|conductor|DJ|record producer|"
                    r"orchestra|duo|trio|supergroup|musical group|girl group|boy band|vocal group|"
                    r"hip hop group|pop group|rock group)s?\b", re.IGNORECASE)
NOT_ARTIST = re.compile(r"\b(album|song|single|EP|soundtrack|record label|genre|festival)s?\b", re.IGNORECASE)


def is_artist(shortdesc: str) -> bool:
    return bool(ARTIST.search(shortdesc)) and not NOT_ARTIST.search(shortdesc)


def load_saved() -> dict[int, list[tuple[int, str]]]:
    """Pages already downloaded -> the artists they link, as (page_id, title)."""
    artist_links = {}
    if not PAGES.exists():
        return artist_links
    for line in open(PAGES, encoding="utf-8"):
        artist_links[json.loads(line)["page_id"]] = []

    # If a run stopped between writing the paragraphs and writing the page,
    # some paragraphs have no page: we drop them (the page will be downloaded again).
    lines = open(PASSAGES, encoding="utf-8").readlines()
    kept = []
    for line in lines:
        passage = json.loads(line)
        if passage["page_id"] in artist_links:
            kept.append(line)
            artist_links[passage["page_id"]] += [(link["target_id"], link["target"])
                                                 for link in passage["links"] if link["is_artist"]]
    if len(kept) < len(lines):
        tmp = PASSAGES.with_suffix(".tmp")  # temporary file + rename: an interruption here loses no data
        tmp.write_text("".join(kept), encoding="utf-8")
        tmp.replace(PASSAGES)
    return artist_links


def read_seeds(categories_file: str) -> list[tuple[int, str]]:
    """The seeds as (page_id, title): the pages of the categories in the file, only those that are artists."""
    categories = [line.strip() for line in open(categories_file, encoding="utf-8")
                  if line.strip() and not line.startswith("#")]
    titles = list(dict.fromkeys(t for c in categories for t in wikipedia.category_members(c)))  # without duplicates
    pages = wikipedia.resolve(titles).values()
    seeds = [(page["page_id"], page["title"]) for page in pages if is_artist(page["shortdesc"])]
    print(f"Seeds: {len(seeds)} artists out of {len(titles)} pages in {len(categories)} categories")
    return seeds


def resolve_links(items: list, known: dict) -> None:
    """Completes the links with the canonical page (after redirects), page_id and is_artist."""
    new_titles = list(dict.fromkeys(link.target for p in items for link in p.links if link.target not in known))
    known.update(wikipedia.resolve(new_titles))
    for p in items:
        for link in p.links:
            if link.target in known:
                info = known[link.target]
                link.target, link.target_id = info["title"], info["page_id"]
                link.is_artist = is_artist(info["shortdesc"])


def resolve_genres(titles: list[str], known: dict) -> list[str]:
    """The genres with their canonical title ("Hip hop music" -> "Hip-hop"): so every genre is a single node."""
    known.update(wikipedia.resolve([t for t in titles if t not in known]))
    return list(dict.fromkeys(known[t]["title"] for t in titles if t in known))  # without duplicates


def save(page: dict, items: list, distance: int, country: str, genres: list[str]) -> None:
    """First the paragraphs, then the page: a page in pages.jsonl is complete."""
    with open(PASSAGES, "a", encoding="utf-8") as f:
        f.writelines(p.model_dump_json() + "\n" for p in items)
    shortdesc = (page["properties"] or {}).get("wikibase-shortdesc", "")
    row = Page(page_id=page["pageid"], title=page["title"], shortdesc=shortdesc, depth=distance,
               url="https://en.wikipedia.org/wiki/" + page["title"].replace(" ", "_"), country=country, genres=genres)
    with open(PAGES, "a", encoding="utf-8") as f:
        f.write(row.model_dump_json() + "\n")


def crawl(seeds: list[tuple[int, str]], depth: int, max_pages: int) -> None:
    artist_links = load_saved()  # the pages downloaded so far: page_id -> linked artists
    print(f"Pages already downloaded: {len(artist_links)}")
    known = {}                   # linked title -> canonical page (avoids repeated requests)

    queue = deque()              # BFS queue: (page_id, title, distance from the seeds)
    queued = set()               # page_ids already queued in this run
    for page_id, title in seeds:
        if page_id not in queued:
            queued.add(page_id)
            queue.append((page_id, title, 0))

    while queue and len(artist_links) < max_pages:
        page_id, title, distance = queue.popleft()

        if page_id not in artist_links:  # new page: download it
            page = wikipedia.download(page_id)
            if page is None:
                continue
            items = passages(page["text"], page_id, page["title"])
            resolve_links(items, known)
            country, genres = infobox(page["text"])
            save(page, items, distance, country, resolve_genres(genres, known))
            artist_links[page_id] = [(link.target_id, link.target)
                                     for p in items for link in p.links if link.is_artist]
            print(f"{len(artist_links)}/{max_pages}  {title}  (distance {distance}, queued {len(queue)})")

        # New or already downloaded, the page is expanded in the same way
        if distance < depth:
            for target_id, target_title in artist_links[page_id]:
                if target_id not in queued:
                    queued.add(target_id)
                    queue.append((target_id, target_title, distance + 1))

    print(f"Done: {len(artist_links)} pages in {PAGES}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--categories", default="data/categories.txt", help="file with one category per line")
    parser.add_argument("--depth", type=int, default=2)
    parser.add_argument("--max-pages", type=int, default=3000)
    args = parser.parse_args()

    PAGES.parent.mkdir(parents=True, exist_ok=True)
    crawl(read_seeds(args.categories), args.depth, args.max_pages)


if __name__ == "__main__":
    main()
