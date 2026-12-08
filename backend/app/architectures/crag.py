"""4. Corrective RAG (CRAG): grade what came back before the LLM sees it.
Correct -> keep the relevant chunks. Ambiguous -> relevant chunks + web.
Incorrect -> throw them away and use the web (or decline)."""

from typing import Literal

from pydantic import BaseModel

from .. import llm
from ..config import settings
from ..llm import Trace
from .base import answer, result, vector_search, web_search


class _Grade(BaseModel):
    id: int
    verdict: Literal["relevant", "partial", "irrelevant"]


class _Grades(BaseModel):
    grades: list[_Grade]


def run(question: str) -> dict:
    trace = Trace()
    candidates = vector_search(question, settings.TOP_K + 2, trace)
    listing = "\n\n".join(f"[{i}] {s['text'][:700]}" for i, s in enumerate(candidates))
    graded = llm.generate(
        f"Question: {question}\n\nPassages:\n{listing}\n\n"
        "Grade every passage: 'relevant' if it helps answer the question, 'partial' if it "
        "is on topic but does not answer it, 'irrelevant' otherwise.",
        trace,
        schema=_Grades,
        temperature=0,
    )
    verdicts = {g.id: g.verdict for g in graded.grades}
    keep = [s for i, s in enumerate(candidates) if verdicts.get(i) == "relevant"]
    partial = [s for i, s in enumerate(candidates) if verdicts.get(i) == "partial"]

    if keep:
        action = "correct"
    elif partial:
        action = "ambiguous"
    else:
        action = "incorrect"
    trace.step(
        "check_retrieval",
        "Retrieval grader",
        f"{len(keep)} relevant, {len(partial)} partial, "
        f"{len(candidates) - len(keep) - len(partial)} irrelevant -> {action}",
        verdicts={str(k): v for k, v in verdicts.items()},
    )

    sources = keep[: settings.TOP_K]
    if action != "correct":
        sources = partial[:2] + web_search(question, trace)
    note = "" if action == "correct" else "Some sources may be from the web; say which."
    return result("crag", answer(question, sources, trace, note=note), sources, trace, action=action)
