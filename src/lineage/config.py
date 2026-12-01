"""Data paths and configuration read from .env."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

DATA = Path(os.getenv("LINEAGE_DATA", "data"))
PAGES = DATA / "pages.jsonl"          # one line per artist
PASSAGES = DATA / "passages.jsonl"    # one line per paragraph
EXTRACTED = DATA / "extracted.jsonl"  # output of the IE pipeline, input of the KG
MODELS = DATA / "models"              # trained or downloaded models

WIKI_API = "https://en.wikipedia.org/w/api.php"
WIKI_USER_AGENT = os.getenv("WIKI_USER_AGENT", "music-lineage/0.1 (course project)")

NEO4J_URI = os.getenv("NEO4J_URI", "bolt://localhost:7687")
NEO4J_USER = os.getenv("NEO4J_USER", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "lineage-password")

EMBED_MODEL = os.getenv("EMBED_MODEL", "Qwen/Qwen3-Embedding-0.6B")


def env(name: str, default: str | None = None) -> str | None:
    """Environment variable; empty strings count as missing."""
    return os.getenv(name) or default
