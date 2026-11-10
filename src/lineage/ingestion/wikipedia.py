"""Le chiamate alla MediaWiki API di en.wikipedia che ci servono.

Wikipedia limita le richieste: 200 al minuto se il User-Agent contiene un contatto
(email o URL, vedi WIKI_USER_AGENT in .env), 10 al minuto altrimenti.
"""
import time

import requests

from ..config import WIKI_API, WIKI_USER_AGENT

PAUSE = 0.4  # secondi tra due richieste: circa 150 al minuto

session = requests.Session()
session.headers["User-Agent"] = WIKI_USER_AGENT


def call(**params) -> dict:
    """Una richiesta all'API. Se Wikipedia risponde 429 (troppe richieste), aspetta e riprova."""
    params.update(format="json", formatversion=2)
    while True:
        time.sleep(PAUSE)
        response = session.get(WIKI_API, params=params, timeout=60)
        if response.status_code == 429:
            time.sleep(int(response.headers.get("Retry-After", 10)))
            continue
        response.raise_for_status()
        return response.json()


def download(title: str) -> dict | None:
    """HTML e proprietà (tra cui la short description) di una pagina. None se non esiste."""
    data = call(action="parse", page=title, prop="text|properties", redirects=1)
    return data.get("parse")


def resolve(titles: list[str]) -> dict[str, dict]:
    """Titolo linkato -> pagina canonica {"title", "page_id", "shortdesc"}.

    Un link può puntare a un redirect ("The Stones" -> "The Rolling Stones"): l'API lo risolve.
    L'API accetta al massimo 50 titoli per richiesta.
    """
    found = {}
    for i in range(0, len(titles), 50):
        batch = titles[i:i + 50]
        query = call(action="query", titles="|".join(batch), redirects=1,
                     prop="pageprops", ppprop="wikibase-shortdesc")["query"]
        renamed = {r["from"]: r["to"] for r in query.get("normalized", []) + query.get("redirects", [])}
        pages = {p["title"]: p for p in query["pages"] if "pageid" in p}  # le pagine inesistenti non hanno pageid
        for title in batch:
            name = renamed.get(title, title)
            name = renamed.get(name, name)  # prima la normalizzazione, poi il redirect
            if name in pages:
                page = pages[name]
                found[title] = {"title": page["title"], "page_id": page["pageid"],
                                "shortdesc": page.get("pageprops", {}).get("wikibase-shortdesc", "")}
    return found


def category_members(category: str) -> list[str]:
    """Titoli delle pagine di una categoria (senza scendere nelle sottocategorie)."""
    params = dict(action="query", list="categorymembers", cmtitle=category, cmtype="page", cmlimit="max")
    titles = []
    while True:
        data = call(**params)
        titles += [m["title"] for m in data["query"]["categorymembers"]]
        if "continue" not in data:
            return titles
        params.update(data["continue"])  # la risposta arriva a blocchi: chiediamo il successivo
