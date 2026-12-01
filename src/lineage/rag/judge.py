"""The metrics of the answer text: they compare it with the reference answer of the GT.

    rouge_l     the words in common, in the same order (longest common subsequence): it does not understand meaning
    bertscore   every token matched with the most similar one of the other text, by its vector (RoBERTa-large)
    Judge       an LLM (GT_MODEL) gives scores from 1 to 5, with the reason:
                correctness (vs the reference), faithfulness (vs the context), relevance (vs the question)
"""
from pydantic import BaseModel
from rouge_score import rouge_scorer

from ..llm import LLM

ROUGE = rouge_scorer.RougeScorer(["rougeL"])

PROMPT = """You evaluate the answer of a question-answering system. Give three scores from 1 (worst) to 5 (best):
- correctness: does the answer agree with the reference answer? 5 = it has all the facts of the reference and
  nothing that contradicts them. The reference may be incomplete: other facts do not lower the score,
  unless they are surely wrong.
- faithfulness: is everything the answer states supported by the context? 5 = all of it, 1 = almost nothing.
- relevance: does the answer address the question, even if it is wrong? "I do not know" scores 1.
Then give the reason of the scores in one sentence."""


class Judgement(BaseModel):
    correctness: int
    faithfulness: int
    relevance: int
    reason: str


def rouge_l(answer: str, reference: str) -> float:
    return ROUGE.score(reference, answer)["rougeL"].fmeasure


def bertscore(answers: list[str], references: list[str]) -> list[float]:
    """The F1 of BERTScore, rescaled on a baseline: 0 = as similar as two random sentences.
    An empty answer (blocked by the content filter) gets 0, as for ROUGE-L: bert_score fails on empty texts."""
    from bert_score import score  # the first time it downloads RoBERTa-large (1.4 GB)
    full = {i: a for i, a in enumerate(answers) if a.strip()}
    f1 = score(list(full.values()), [references[i] for i in full], lang="en", rescale_with_baseline=True)[2].tolist()
    scores = dict(zip(full, f1))
    return [scores.get(i, 0.0) for i in range(len(answers))]


class Judge:
    def __init__(self, model: str | None = None):
        self.llm = LLM(model, prefix="GT")  # the strong LLM, as for the GT

    def judge(self, question: str, reference: str, context: str, answer: str) -> Judgement:
        user = (f"Question: {question}\n\nReference answer: {reference}\n\n"
                f"Context:\n{context or '(no context)'}\n\nAnswer to evaluate: {answer}")
        return self.llm.structured([{"role": "system", "content": PROMPT}, {"role": "user", "content": user}], Judgement)
