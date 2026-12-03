"""Agentic RAG: for every question the agent chooses what to search, the graph or the text, and how many times.
In L2 the recipe was fixed (e.g. graph+dense: 30 facts of the graph, then the paragraphs); here the LLM decides,
and it answers after reading what the tools returned.

Evaluated as the retrievers of L2, on the same questions and with the same judge -> data/rag/answers_agent.jsonl,
which also keeps the tools called for every question.

    python -m lineage.agents.rag
"""
import time
from concurrent.futures import ThreadPoolExecutor

from langgraph.errors import GraphRecursionError
from openai import APITimeoutError, BadRequestError
from pydantic import BaseModel, Field
from tqdm import tqdm

from .. import jsonl
from ..ie.corpus import Corpus
from ..ie.linking.dictionary import Dictionary
from ..rag import evaluate as rag_eval
from ..rag.gold import OUT, QUESTIONS, TYPES
from ..rag.judge import Judge, bertscore, rouge_l
from ..tools.kg import get_influences, influence_path, search_artist
from ..tools.text import search_paragraphs
from . import agent_llm, build_agent, tokens

TOOLS = [search_artist, get_influences, influence_path, search_paragraphs]

PROMPT = """You answer questions about musical artists with the tools.
- The influences between artists are in the graph: find the exact names with search_artist, then use get_influences
  or influence_path.
- The other facts (sound, members, history, records) are in the paragraphs of Wikipedia: search_paragraphs.
Answer only with what the tools return: if they do not contain the answer, say that you do not know.
Write the whole answer in one or two sentences of plain text, names included."""


class Named(BaseModel):
    artists: list[str] = Field(description="the artists that answer the question, as named in the answer; "
                                           "empty if the answer does not know")


def evaluate(questions: list[dict], corpus: Corpus, name: str = "agent", workers: int = 16) -> None:
    """The agent on every question, then the judge and the metrics of L2 -> data/rag/answers_<name>.jsonl."""
    agent, judge, llm = build_agent(TOOLS, PROMPT), Judge(), agent_llm()
    dictionary = Dictionary(corpus, kb=corpus.artists)

    def one(q: dict) -> dict:
        start, messages = time.perf_counter(), []
        try:
            messages = agent.invoke({"messages": [("user", q["question"])]}, {"recursion_limit": 25})["messages"]
        except (BadRequestError, GraphRecursionError, APITimeoutError):  # Azure's content filter, too many steps,
            pass  # or no answer from Azure in time: no answer
        seconds = time.perf_counter() - start
        answer = messages[-1].text if messages else ""
        read = "\n\n".join(m.text for m in messages if m.type == "tool")  # what the agent read: for faithfulness
        try:
            named = llm.structured([{"role": "user", "content": f"Question: {q['question']}\nAnswer: {answer}"}], Named)
            j = judge.judge(q["question"], q["reference"], read, answer).model_dump()
        except BadRequestError:  # Azure's content filter
            named, j = Named(artists=[]), {"correctness": None, "faithfulness": None, "relevance": None, "reason": ""}
        return {"id": q["id"], "answer": answer, "artists": rag_eval.pages(dictionary, named.artists), **j,
                "seconds": seconds, "tokens": tokens(messages), "llm_calls": sum(m.type == "ai" for m in messages),
                "tools": [call["name"] for m in messages if m.type == "ai" for call in m.tool_calls]}

    with ThreadPoolExecutor(workers) as pool:
        rows = list(tqdm(pool.map(one, questions), total=len(questions)))
    references = [q["reference"] for q in questions]
    for row, reference, f1 in zip(rows, references, bertscore([r["answer"] for r in rows], references)):
        row.update(rouge_l=rouge_l(row["answer"], reference), bertscore=f1)
    jsonl.write(OUT / f"answers_{name}.jsonl", rows)


def tool_usage(questions: list[dict], name: str = "agent") -> None:
    """How many times the agent called each tool, and the LLM, on average for every type of question."""
    kind = {q["id"]: q["type"] for q in questions}
    rows = list(jsonl.read(OUT / f"answers_{name}.jsonl"))
    names = [tool.__name__ for tool in TOOLS]
    print(f"{'':<13}" + "".join(f"{n:>16}" for n in names) + f"{'LLM calls':>11}")
    for t in TYPES:
        mine = [r for r in rows if kind[r["id"]] == t]
        print(f"{t:<13}" + "".join(f"{rag_eval.mean(r['tools'].count(n) for r in mine):16.2f}" for n in names)
              + f"{rag_eval.mean(r['llm_calls'] for r in mine):11.2f}")


def pass_k(questions: list[dict], runs: list[str]) -> None:
    """The same questions answered in several runs (answers_<run>.jsonl). pass@1: the share of right answers
    (correctness >= 4) in one run, on average; pass^k: the share of questions answered right in all the k runs
    (τ-bench, Yao et al. 2024). An agent right only sometimes is not reliable."""
    right = [{r["id"]: (r["correctness"] or 0) >= 4 for r in jsonl.read(OUT / f"answers_{run}.jsonl")} for run in runs]
    print(f"{'':<13}{'pass@1':>8}{f'pass^{len(runs)}':>8}")
    for t in TYPES:
        ids = [q["id"] for q in questions if q["type"] == t and q["id"] in right[0]]
        print(f"{t:<13}{rag_eval.mean(run[i] for run in right for i in ids):8.2f}"
              f"{rag_eval.mean(all(run[i] for run in right) for i in ids):8.2f}")


def main():
    questions = list(jsonl.read(QUESTIONS))
    evaluate(questions, Corpus())
    rag_eval.report(questions, "answers", "correct")
    tool_usage(questions)


if __name__ == "__main__":
    main()
