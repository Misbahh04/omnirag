"""5. Self-RAG (judge version): answer, then check every sentence against the sources.
Unsupported sentences trigger one rewrite that keeps only what the sources back up."""

from typing import Literal

from pydantic import BaseModel

from .. import llm
from ..config import settings
from ..llm import Trace
from .base import ANSWER_SYSTEM, answer, numbered, result, vector_search


class _Claim(BaseModel):
    sentence: str
    support: Literal["supported", "partial", "unsupported"]


class _Critique(BaseModel):
    claims: list[_Claim]
    useful: bool


def _critique(question: str, ans: str, sources: list[dict], trace: Trace) -> _Critique:
    return llm.generate(
        f"Sources:\n{numbered(sources)}\n\nQuestion: {question}\n\nAnswer:\n{ans}\n\n"
        "Split the answer into its sentences. For each, say whether the sources fully support "
        "it, partly support it, or do not support it. Also say whether the answer is useful "
        "for the question.",
        trace,
        schema=_Critique,
        temperature=0,
    )


def run(question: str) -> dict:
    trace = Trace()
    sources = vector_search(question, settings.TOP_K, trace)
    ans = answer(question, sources, trace)
    if not sources:
        return result("selfrag", ans, sources, trace, critique=[])

    crit = _critique(question, ans, sources, trace)
    bad = [c for c in crit.claims if c.support == "unsupported"]
    trace.step(
        "check_answer",
        "Self-critique",
        f"{len(crit.claims) - len(bad)}/{len(crit.claims)} sentences supported, "
        f"useful={crit.useful}",
    )

    if bad:
        trace.step("loop", "Revise", f"rewriting without {len(bad)} unsupported sentence(s)")
        ans = llm.generate(
            f"Sources:\n{numbered(sources)}\n\nQuestion: {question}\n\nDraft answer:\n{ans}\n\n"
            "These sentences are not supported by the sources:\n"
            + "\n".join(f"- {c.sentence}" for c in bad)
            + "\n\nRewrite the answer, keeping only what the sources support.",
            trace,
            system=ANSWER_SYSTEM,
        )
        trace.step("generation", "Revised answer", "unsupported claims removed")
        crit = _critique(question, ans, sources, trace)
        trace.step(
            "check_answer",
            "Re-check",
            f"{sum(c.support != 'unsupported' for c in crit.claims)}/{len(crit.claims)} supported",
        )

    return result(
        "selfrag", ans, sources, trace, critique=[c.model_dump() for c in crit.claims]
    )
