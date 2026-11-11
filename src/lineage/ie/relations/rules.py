"""Relazioni a regole: pattern sull'albero a dipendenze di spaCy (DependencyMatcher).

    passive             "X was influenced by Y", "a band inspired by Y"
    active              "Y influenced X"
    cite_as             "X cited Y as an influence"
    influence_on        "Y's influence on X", "Y was an influence on X"
    influences_include  "Their influences include Y"
    influence_from      "X drew inspiration from Y", "influences such as Y"

Precisione alta, recall bassa: è la baseline. Richiede: python -m spacy download en_core_web_sm
"""
import spacy
from spacy.matcher import DependencyMatcher

from ...schema import Triple
from . import unique

VERBS = ["influence", "inspire"]
CITE = ["cite", "name", "list", "credit", "mention", "acknowledge", "call", "consider", "regard", "describe"]
NOUNS = ["influence", "inspiration"]
ROLES = ["influence", "inspiration", "idol", "hero"]

PATTERNS = {
    "passive": [
        {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"LEMMA": {"IN": VERBS}}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "agent", "RIGHT_ATTRS": {"DEP": "agent"}},
        {"LEFT_ID": "agent", "REL_OP": ">", "RIGHT_ID": "influencer", "RIGHT_ATTRS": {"DEP": "pobj"}},
    ],
    "active": [
        {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"LEMMA": {"IN": VERBS}, "POS": "VERB"}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "influenced", "RIGHT_ATTRS": {"DEP": "dobj"}},
    ],
    "cite_as": [
        {"RIGHT_ID": "verb", "RIGHT_ATTRS": {"LEMMA": {"IN": CITE}}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "influencer", "RIGHT_ATTRS": {"DEP": {"IN": ["dobj", "nsubjpass"]}}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "as", "RIGHT_ATTRS": {"LOWER": "as"}},
        {"LEFT_ID": "as", "REL_OP": ">", "RIGHT_ID": "noun", "RIGHT_ATTRS": {"LEMMA": {"IN": ROLES}}},
    ],
    "influence_on": [
        {"RIGHT_ID": "noun", "RIGHT_ATTRS": {"LEMMA": {"IN": NOUNS}, "POS": "NOUN"}},
        {"LEFT_ID": "noun", "REL_OP": ">", "RIGHT_ID": "on", "RIGHT_ATTRS": {"LOWER": {"IN": ["on", "upon"]}}},
        {"LEFT_ID": "on", "REL_OP": ">", "RIGHT_ID": "influenced", "RIGHT_ATTRS": {"DEP": "pobj"}},
    ],
    "influences_include": [
        {"RIGHT_ID": "noun", "RIGHT_ATTRS": {"LEMMA": {"IN": NOUNS}, "DEP": "nsubj"}},
        {"LEFT_ID": "noun", "REL_OP": "<", "RIGHT_ID": "verb", "RIGHT_ATTRS": {"LEMMA": {"IN": ["include", "be", "comprise"]}}},
        {"LEFT_ID": "verb", "REL_OP": ">", "RIGHT_ID": "influencer", "RIGHT_ATTRS": {"DEP": {"IN": ["dobj", "attr"]}}},
    ],
    "influence_from": [
        {"RIGHT_ID": "noun", "RIGHT_ATTRS": {"LEMMA": {"IN": NOUNS}, "POS": "NOUN"}},
        {"LEFT_ID": "noun", "REL_OP": ">", "RIGHT_ID": "prep", "RIGHT_ATTRS": {"LOWER": {"IN": ["from", "including", "like", "as"]}}},
        {"LEFT_ID": "prep", "REL_OP": ">", "RIGHT_ID": "influencer", "RIGHT_ATTRS": {"DEP": "pobj"}},
    ],
}
# Il matcher restituisce i token nell'ordine del pattern: questi sono i loro nomi
ROLE_ORDER = {name: [step["RIGHT_ID"] for step in pattern] for name, pattern in PATTERNS.items()}

SUBJECT_WORDS = {"he", "she", "they", "him", "her", "them", "his", "their", "its", "it", "i", "we", "my", "our"}
SUBJECT_NOUNS = {"band", "group", "duo", "trio", "singer", "musician", "rapper", "artist", "act", "songwriter",
                 "music", "sound", "style", "work"}
RELATIVE = {"who", "whom", "which", "that"}


def children(tok, dep: str) -> list:
    return [c for c in tok.children if c.dep_ == dep] if tok is not None else []


def subject_of(verb, depth: int = 0) -> list:
    """Il soggetto di un verbo; per "X formed in 1990 and influenced Y" lo cerca nel verbo coordinato."""
    subject = children(verb, "nsubj") + children(verb, "nsubjpass")
    if subject:
        return [verb.head] if subject[0].lower_ in RELATIVE and verb.dep_ == "relcl" else subject
    if verb.dep_ in ("conj", "xcomp", "advcl", "ccomp") and depth < 3 and verb.head is not verb:
        return subject_of(verb.head, depth + 1)
    return []


def arguments(rule: str, doc, ids: dict[str, int]) -> tuple[list, list]:
    """I token dell'influenzato e dell'influencer. Lista vuota = il soggetto della pagina; None = non trovato."""
    verb = doc[ids["verb"]] if "verb" in ids else None
    noun = doc[ids["noun"]] if "noun" in ids else None
    if rule == "passive":
        influenced = children(verb, "nsubjpass")
        if influenced and influenced[0].lower_ in RELATIVE or not influenced and verb.dep_ in ("acl", "relcl"):
            influenced = [verb.head]  # "a band influenced by Y", "Radiohead, who were influenced by Y"
        return influenced, [doc[ids["influencer"]]]
    if rule == "active":
        return [doc[ids["influenced"]]], subject_of(verb)
    if rule == "cite_as":
        cited = doc[ids["influencer"]]
        if cited.dep_ == "dobj":  # "X cited Y as ..."
            return subject_of(verb), [cited]
        return [p for agent in children(verb, "agent") for p in children(agent, "pobj")], [cited]  # "Y was cited ... by X"
    if rule == "influence_on":
        influencer = (children(noun, "poss")
                      or [p for of in noun.children if of.lower_ == "of" for p in children(of, "pobj")]
                      or (subject_of(noun.head) if noun.dep_ in ("attr", "dobj") else [])
                      or ([noun.head] if noun.dep_ == "appos" else None))  # "R.E.M., a major influence on X"
        return [doc[ids["influenced"]]], influencer
    if rule == "influences_include":
        return children(noun, "poss"), [doc[ids["influencer"]]]
    influenced = children(noun, "poss") or (subject_of(noun.head) if noun.dep_ in ("dobj", "attr", "nsubj") else [])
    return influenced, [doc[ids["influencer"]]]  # influence_from


class RulesRE:
    def __init__(self, model: str = "en_core_web_sm"):
        self.nlp = spacy.load(model, disable=["ner"])
        self.matcher = DependencyMatcher(self.nlp.vocab)
        for name, pattern in PATTERNS.items():
            self.matcher.add(name, [pattern])

    def resolve(self, tok, tok2ent: dict[int, int], subject: int, depth: int = 0) -> list[int]:
        """Da un token agli artisti: menzione, apposizione, "the soundtracks of X", "groups such as X",
        pronomi e "the band" (= il soggetto della pagina)."""
        if tok.i in tok2ent:
            return [tok2ent[tok.i]]
        for c in tok.children:
            if c.dep_ in ("appos", "compound") and c.i in tok2ent:
                return [tok2ent[c.i]]
        if tok.lower_ in SUBJECT_WORDS:
            return [subject]
        if depth < 2:
            for c in children(tok, "poss"):  # "Their albums", "Pink Floyd's music"
                if found := self.resolve(c, tok2ent, subject, depth + 1):
                    return found
            nested = [e for prep in tok.children if prep.dep_ == "prep" and prep.lower_ in ("of", "as", "including", "like")
                      for p in children(prep, "pobj") for c in (p, *p.conjuncts)
                      for e in self.resolve(c, tok2ent, subject, depth + 1)]
            if nested:
                return nested
        named = any(c.dep_ in ("appos", "compound") and c.pos_ == "PROPN" for c in tok.children)  # "the band R.E.M."
        if tok.lemma_.lower() in SUBJECT_NOUNS and any(c.lower_ in ("the", "this") for c in tok.children) and not named:
            return [subject]
        return []

    def entities(self, toks: list, tok2ent: dict[int, int], subject: int) -> list[int]:
        if not toks:
            return [subject]  # soggetto implicito della pagina
        return [e for t in toks for c in (t, *t.conjuncts) for e in self.resolve(c, tok2ent, subject)]  # "X and Y"

    def extract(self, passage, mentions) -> list[Triple]:
        if not any(m.page_id != passage.page_id for m in mentions):
            return []
        doc = self.nlp(passage.text)
        tok2ent = {}  # indice del token -> page_id dell'artista menzionato
        for m in mentions:
            for t in doc.char_span(m.start, m.end, alignment_mode="expand") or []:
                tok2ent[t.i] = m.page_id
        triples = []
        for match_id, token_ids in self.matcher(doc):
            rule = self.nlp.vocab.strings[match_id]
            influenced, influencer = arguments(rule, doc, dict(zip(ROLE_ORDER[rule], token_ids)))
            if influencer is None:  # l'influencer non è nella frase: meglio nessuna relazione che una sbagliata
                continue
            sentence = doc[token_ids[0]].sent.text
            for head in self.entities(influenced, tok2ent, passage.page_id):
                for tail in self.entities(influencer, tok2ent, passage.page_id):
                    triples.append(Triple(head=head, tail=tail, evidence=sentence))
        return unique(triples)
