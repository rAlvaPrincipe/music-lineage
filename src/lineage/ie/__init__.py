"""Information Extraction in tre fasi: NER (ner/), linking (linking/), relazioni (relations/).

Ogni fase ha la stessa forma: gold.py costruisce la GT, un file per modello, evaluate.py li confronta.
pipeline.py le esegue in sequenza su tutto il corpus; end2end.py fa tutto in un passo con un LLM.
"""
