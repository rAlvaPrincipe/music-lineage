"""Information Extraction in three steps: NER (ner/), linking (linking/), relations (relations/).

Every step has the same shape: gold.py builds the GT, one file per model, evaluate.py compares them.
pipeline.py runs them in sequence on the whole corpus; end2end.py does everything in one step with an LLM.
"""
