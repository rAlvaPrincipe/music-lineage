"""Dall'HTML di una pagina Wikipedia ai paragrafi di prosa, con sezione e link."""
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString

from ..schema import Link, Passage

# Sezioni senza prosa utile
SKIP_SECTIONS = {"References", "Notes", "Citations", "Sources", "External links", "Further reading",
                 "See also", "Discography", "Filmography", "Awards and nominations", "Band members",
                 "Members", "Personnel"}


def link_target(href: str) -> str | None:
    """'/wiki/The_Beatles#History' -> 'The Beatles'. None per i link esterni e per File:, Help:, ..."""
    if not href.startswith("/wiki/"):
        return None
    title = unquote(href[len("/wiki/"):]).split("#")[0].replace("_", " ")
    return None if ":" in title else title


def text_and_links(paragraph) -> tuple[str, list[Link]]:
    """Il testo del paragrafo e, per ogni link interno, la sua posizione nel testo."""
    text = ""
    links = []

    def visit(node):
        nonlocal text
        for child in node.children:
            if isinstance(child, NavigableString):
                text += str(child)
            elif child.name == "a" and link_target(child.get("href", "")):
                start = len(text)
                visit(child)  # il testo dentro il link è l'ancora
                if len(text) > start:
                    links.append(Link(start=start, end=len(text), anchor=text[start:],
                                      target=link_target(child["href"])))
            else:
                visit(child)

    visit(paragraph)
    return text.rstrip(), links


def passages(html: str, page_id: int, title: str) -> list[Passage]:
    """Un Passage per ogni paragrafo di prosa. La sezione viene dai titoli h2 e h3."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.select("sup, style"):  # note [1], [citation needed], CSS
        tag.decompose()

    result = []
    section, subsection = "Lead", ""
    for el in soup.find_all(["h2", "h3", "p"]):  # nell'ordine in cui compaiono nella pagina
        if el.name == "h2":
            section, subsection = el.get_text(strip=True), ""
        elif el.name == "h3":
            subsection = el.get_text(strip=True)
        elif section not in SKIP_SECTIONS and not el.find_parent("table"):
            text, links = text_and_links(el)
            if len(text) >= 40:  # salta i paragrafi vuoti o quasi
                result.append(Passage(passage_id=f"{page_id}:{len(result)}", page_id=page_id, title=title,
                                      section=f"{section} > {subsection}" if subsection else section,
                                      text=text, links=links))
    return result
