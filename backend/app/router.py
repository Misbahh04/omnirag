"""The Multiplex: one cheap LLM call picks the architecture that suits the question."""

from typing import Literal

from pydantic import BaseModel

from . import llm
from .architectures import ARCHITECTURES
from .llm import Trace
from .store import store

GUIDE = """- naive: a simple, specific fact lookup worded like the documents.
- advanced: a specific question that needs exact terms, names, numbers or codes found.
- hyde: a vague, short or conceptual question worded differently from how documents would say it.
- crag: the documents may not cover it, or it mixes the documents with general/current knowledge.
- selfrag: high-stakes questions where every claim must be backed (policy, legal, medical, numbers).
- agentic: multi-part, comparison or multi-step questions that need several separate searches.
- graphrag: how things are connected across the documents, or the main themes/overview of everything."""


class _Choice(BaseModel):
    arch: Literal["naive", "advanced", "hyde", "crag", "selfrag", "agentic", "graphrag"]
    reason: str


def route(question: str) -> dict:
    trace = Trace()
    choice = llm.generate(
        f"Pick the best retrieval architecture for this question.\n\n{GUIDE}\n\n"
        f"Question: {question}\n\nGive a one-sentence reason.",
        trace,
        schema=_Choice,
        temperature=0,
    )
    arch, reason = choice.arch, choice.reason
    if arch == "graphrag" and not store.graph:
        arch, reason = "agentic", reason + " (Knowledge graph not built yet, so using Agentic RAG.)"
    trace.step("query", "Router", f"{arch}: {reason}")
    return {"arch": arch, "reason": reason, "trace": trace.summary()}


def route_and_run(question: str) -> dict:
    r = route(question)
    res = ARCHITECTURES[r["arch"]]["run"](question)
    rt = r["trace"]
    t = res["trace"]
    # Fold the router's own call into the totals so the cost is honest.
    t["llm_calls"] += rt["llm_calls"]
    t["tokens_in"] += rt["tokens_in"]
    t["tokens_out"] += rt["tokens_out"]
    for s in t["steps"]:
        s["at_ms"] += rt["latency_ms"]
    t["latency_ms"] += rt["latency_ms"]
    t["steps"] = rt["steps"] + t["steps"]
    t["stages_used"] = sorted(set(t["stages_used"]) | {"query"}, key=llm.STAGES.index)
    res["routed"] = {"arch": r["arch"], "reason": r["reason"]}
    return res
