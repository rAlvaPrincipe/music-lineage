"""Percorsi dei dati e configurazione letta da .env."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA = Path(os.getenv("LINEAGE_DATA", "data"))
PAGES = DATA / "pages.jsonl"            # una riga per pagina-artista
PASSAGES = DATA / "passages.jsonl"      # una riga per paragrafo (= chunk)
STATE = DATA / "crawl_state.json"       # coda del crawl, per riprendere dopo un'interruzione
GOLD = DATA / "gold"
RUNS = DATA / "runs"
EVAL = DATA / "eval"
MODELS = DATA / "models"
PRICES = DATA / "prices.json"

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_USER_AGENT = os.getenv("WIKI_USER_AGENT", "music-lineage/0.1 (course project)")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "lineage-password")

EMBED_MODEL = os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5")


def env(name: str, default: str | None = None) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else default
