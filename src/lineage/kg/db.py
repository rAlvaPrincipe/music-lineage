"""Connessione a Neo4j (si avvia con: docker compose up -d).

    from lineage.kg.db import run
    run("MATCH (a:Artist {name: $name}) RETURN a.shortdesc AS shortdesc", name="Radiohead")
"""
from neo4j import GraphDatabase

from ..config import NEO4J_PASSWORD, NEO4J_URI, NEO4J_USER

driver = GraphDatabase.driver(NEO4J_URI, auth=(NEO4J_USER, NEO4J_PASSWORD))


def run(query: str, **params) -> list[dict]:
    """Esegue una query Cypher con i suoi parametri ($nome) e restituisce le righe come dizionari."""
    with driver.session() as session:
        return session.run(query, **params).data()


def write(query: str, rows: list[dict], batch: int = 1000) -> None:
    """Scrive molte righe, 1000 per transazione: la query le scorre con UNWIND $rows."""
    for i in range(0, len(rows), batch):
        run(query, rows=rows[i:i + batch])
