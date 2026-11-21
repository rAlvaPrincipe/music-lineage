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
    return [c for c in tok.children if c.dep_ == dep]


def subject_of(verb) -> list:
    """Il soggetto di un verbo. Se non ce l'ha, è quello del verbo da cui dipende:
    in "X formed in 1990 and influenced Y" il soggetto di "influenced" è quello di "formed"."""
    subject = children(verb, "nsubj") + children(verb, "nsubjpass")
    if subject and subject[0].lower_ in RELATIVE and verb.dep_ == "relcl":
        return [verb.head]  # "Radiohead, who influenced Y": "who" sta per la parola da cui dipende la frase
    if subject:
        return subject
    if verb.dep_ in ("conj", "xcomp", "advcl", "ccomp"):
        return subject_of(verb.head)
    return []


def arguments(rule: str, t: dict) -> tuple[list, list | None]:
    """I token dell'influenzato e dell'influencer, dai token trovati dal pattern (t).
    Lista vuota = il soggetto della pagina; None = non trovato."""
    if rule == "passive":
        verb = t["verb"]
        influenced = children(verb, "nsubjpass")
        if (influenced and influenced[0].lower_ in RELATIVE) or (not influenced and verb.dep_ in ("acl", "relcl")):
            influenced = [verb.head]  # "Radiohead, who were influenced by Y", "a band influenced by Y"
        return influenced, [t["influencer"]]
    if rule == "active":
        return [t["influenced"]], subject_of(t["verb"])
    if rule == "cite_as":
        verb, cited = t["verb"], t["influencer"]
        if cited.dep_ == "dobj":  # "X cited Y as ..."
            return subject_of(verb), [cited]
        return [p for agent in children(verb, "agent") for p in children(agent, "pobj")], [cited]  # "Y was cited ... by X"
    noun = t["noun"]
    if rule == "influence_on":
        influencer = (children(noun, "poss")                                                       # "Y's influence on X"
                      or [p for of in noun.children if of.lower_ == "of" for p in children(of, "pobj")]  # "the influence of Y"
                      or (subject_of(noun.head) if noun.dep_ in ("attr", "dobj") else [])            # "Y was an influence on X"
                      or ([noun.head] if noun.dep_ == "appos" else None))                           # "Y, an influence on X"
        return [t["influenced"]], influencer
    if rule == "influences_include":
        return children(noun, "poss"), [t["influencer"]]
    influenced = children(noun, "poss") or (subject_of(noun.head) if noun.dep_ in ("dobj", "attr", "nsubj") else [])
    return influenced, [t["influencer"]]  # influence_from


def resolve(tok, tok2ent: dict[int, int], subject: int) -> list[int]:
    """Gli artisti a cui si riferisce un token."""
    if tok.i in tok2ent:  # una menzione
        return [tok2ent[tok.i]]
    for c in tok.children:  # "the band R.E.M."
        if c.dep_ in ("appos", "compound") and c.i in tok2ent:
            return [tok2ent[c.i]]
    if tok.lower_ in SUBJECT_WORDS:  # "they", "his": il soggetto della pagina
        return [subject]
    for c in children(tok, "poss"):  # "their albums", "Pink Floyd's music"
        if found := resolve(c, tok2ent, subject):
            return found
    for prep in children(tok, "prep"):  # "the soundtracks of X", "groups such as X and Y"
        if prep.lower_ in ("of", "as", "including", "like"):
            found = [e for p in children(prep, "pobj") for c in (p, *p.conjuncts) for e in resolve(c, tok2ent, subject)]
            if found:
                return found
    named = any(c.dep_ in ("appos", "compound") and c.pos_ == "PROPN" for c in tok.children)
    if tok.lemma_.lower() in SUBJECT_NOUNS and any(c.lower_ in ("the", "this") for c in tok.children) and not named:
        return [subject]  # "the band", "this group": il soggetto della pagina
    return []


def entities(toks: list, tok2ent: dict[int, int], subject: int) -> list[int]:
    """Gli artisti di una lista di token, comprese le coordinate ("X and Y"). Lista vuota = il soggetto."""
    if not toks:
        return [subject]
    return [e for t in toks for c in (t, *t.conjuncts) for e in resolve(c, tok2ent, subject)]


class RulesRE:
    def __init__(self, model: str = "en_core_web_sm"):
        self.nlp = spacy.load(model, disable=["ner"])
        self.matcher = DependencyMatcher(self.nlp.vocab)
        for name, pattern in PATTERNS.items():
            self.matcher.add(name, [pattern])

    def extract(self, passage, mentions) -> list[Triple]:
        if not any(m.page_id != passage.page_id for m in mentions):
            return []  # c'è solo il soggetto della pagina: nessuna coppia possibile
        doc = self.nlp(passage.text)
        tok2ent = {}  # indice del token -> page_id dell'artista menzionato
        for m in mentions:
            for tok in doc.char_span(m.start, m.end, alignment_mode="expand") or []:
                tok2ent[tok.i] = m.page_id
        triples = []
        for match_id, token_ids in self.matcher(doc):
            rule = self.nlp.vocab.strings[match_id]
            influenced, influencer = arguments(rule, {role: doc[i] for role, i in zip(ROLE_ORDER[rule], token_ids)})
            if influencer is None:  # l'influencer non è nella frase: meglio nessuna relazione che una sbagliata
                continue
            sentence = doc[token_ids[0]].sent.text
            for head in entities(influenced, tok2ent, passage.page_id):
                for tail in entities(influencer, tok2ent, passage.page_id):
                    triples.append(Triple(head=head, tail=tail, evidence=sentence))
        return unique(triples)
