"""Connection to Neo4j (start it with: docker compose up -d).

    from lineage.kg.db import run
    run("MATCH (a:Artist {name: $name}) RETURN a.shortdesc AS shortdesc", name="Radiohead")
"""
from neo4j import READ_ACCESS, GraphDatabase, Query

from ..config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def run(query: str, **params) -> list[dict]:
    """Runs a Cypher query with its parameters ($name) and returns the rows as dictionaries."""
    with driver.session() as session:
        return session.run(query, **params).data()


def run_read(query: str, timeout: float = 10, **params) -> list[dict]:
    """Like run, but read-only and with a time limit in seconds: for the queries written by an LLM."""
    with driver.session(default_access_mode=READ_ACCESS) as session:
        return session.run(Query(query, timeout=timeout), **params).data()


def write(query: str, rows: list[dict], batch: int = 1000) -> None:
    """Writes many rows, 1000 per transaction: the query goes through them with UNWIND $rows."""
    for i in range(0, len(rows), batch):
        run(query, rows=rows[i:i + batch])
