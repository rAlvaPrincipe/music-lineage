"""Dall'HTML di una pagina Wikipedia ai paragrafi di prosa (con sezione e link) e ai dati dell'infobox."""
from urllib.parse import unquote

from bs4 import BeautifulSoup, NavigableString

from ..schema import Link, Passage

# Sezioni senza prosa utile
SKIP_SECTIONS = {"References", "Notes", "Citations", "Sources", "External links", "Further reading",
                 "See also", "Discography", "Filmography", "Awards and nominations", "Band members",
                 "Members", "Personnel"}

# La nazione è l'ultima parte del luogo ("Abingdon, Oxfordshire, England"): le varianti diventano un nome solo
COUNTRIES = {"England": "United Kingdom", "Scotland": "United Kingdom", "Wales": "United Kingdom",
             "Northern Ireland": "United Kingdom", "UK": "United Kingdom", "U.K.": "United Kingdom",
             "U.S.": "United States", "US": "United States", "USA": "United States", "U.S.A.": "United States",
             "West Germany": "Germany", "East Germany": "Germany"}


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


def country(place: str) -> str:
    """'Abingdon, Oxfordshire, England' -> 'United Kingdom'."""
    last = place.split(",")[-1].strip()
    return COUNTRIES.get(last, last)


def infobox(html: str) -> tuple[str, list[str]]:
    """Nazione e generi dall'infobox, la tabella in alto a destra della pagina.
    È informazione semi-strutturata: non serve l'IE, basta leggere le righe "Origin" e "Genres"."""
    soup = BeautifulSoup(html, "lxml")
    for tag in soup.select("sup"):  # note [1]
        tag.decompose()
    origin, genres = "", []
    for row in soup.select("table.infobox tr"):
        label, data = row.find("th"), row.find("td")
        if label and data:
            name = label.get_text(strip=True)
            if name == "Origin":
                origin = " ".join(data.get_text().split())
            elif name.startswith("Genre"):  # "Genre" se è uno solo, "Genres" se sono più
                targets = [link_target(a.get("href", "")) for a in data.find_all("a")]
                genres = [t for t in targets if t]
    birthplace = soup.select_one("table.infobox .birthplace")
    if not origin and birthplace:  # per molti musicisti c'è solo il luogo di nascita
        origin = " ".join(birthplace.get_text().split())
    return country(origin), genres
