"""The calls to the en.wikipedia MediaWiki API that we need.

Wikipedia limits the requests: 200 per minute if the User-Agent contains a contact
(email or URL, see WIKI_USER_AGENT in .env), 10 per minute otherwise.
"""
import time

import requests

from ..config import WIKI_API, WIKI_USER_AGENT

PAUSE = 0.4  # seconds between two requests: about 150 per minute

session = requests.Session()
session.headers["User-Agent"] = WIKI_USER_AGENT


def call(**params) -> dict:
    """One request to the API. If Wikipedia answers 429 (too many requests), wait and retry."""
    params.update(format="json", formatversion=2)
    while True:
        time.sleep(PAUSE)
        response = session.get(WIKI_API, params=params, timeout=60)
        if response.status_code == 429:
            time.sleep(int(response.headers.get("Retry-After", 10)))
            continue
        response.raise_for_status()
        return response.json()


def download(page_id: int) -> dict | None:
    """HTML and properties (including the short description) of a page. None if it does not exist."""
    data = call(action="parse", pageid=page_id, prop="text|properties")
    return data.get("parse")


def resolve(titles: list[str]) -> dict[str, dict]:
    """Linked title -> canonical page {"title", "page_id", "shortdesc"}.

    A link can point to a redirect ("The Stones" -> "The Rolling Stones"): the API resolves it.
    The API accepts at most 50 titles per request.
    """
    found = {}
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        query = call(action="query", titles="|".join(batch), redirects=1,
                     prop="pageprops", ppprop="wikibase-shortdesc")["query"]
        renamed = {r["from"]: r["to"] for r in query.get("normalized", []) + query.get("redirects", [])}
        pages = {p["title"]: p for p in query["pages"] if "pageid" in p}  # missing pages have no pageid
        for title in batch:
            name = renamed.get(title, title)
            name = renamed.get(name, name)  # first the normalization, then the redirect
            if name in pages:
                page = pages[name]
                found[title] = {"title": page["title"], "page_id": page["pageid"],
                                "shortdesc": page.get("pageprops", {}).get("wikibase-shortdesc", "")}
    return found


def category_members(category: str) -> list[str]:
    """Titles of the pages in a category (without going down into subcategories)."""
    params = dict(action="query", list="categorymembers", cmtitle=category, cmtype="page", cmlimit="max")
    titles = []
    while True:
        data = call(**params)
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        if "continue" not in data:
            return titles
        params.update(data["continue"])  # the answer comes in chunks: ask for the next one
