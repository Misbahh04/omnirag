"""6. Agentic RAG: a LangGraph loop. The planner decides the next search (documents or
web) until it has enough to answer, up to MAX_STEPS searches, then writes the answer."""

from typing import Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel

from .. import llm
from ..llm import Trace
from .base import answer, hybrid_search, result, web_search

MAX_STEPS = 4
MAX_SOURCES = 10


class _Plan(BaseModel):
    action: Literal["search_docs", "search_web", "answer"]
    query: str
    reason: str


class State(TypedDict):
    question: str
    sources: list[dict]
    searches: list[dict]
    plan: dict
    answer: str


def build(trace: Trace):
    def plan(state: State) -> dict:
        done = "\n".join(
            f"- {s['tool']}: \"{s['query']}\" -> {s['found']} new passages" for s in state["searches"]
        ) or "- nothing yet"
        found = "\n\n".join(f"* {s['text'][:300]}" for s in state["sources"][-6:]) or "(none)"
        p = llm.generate(
            f"You are researching this question: {state['question']}\n\n"
            f"Searches so far:\n{done}\n\nLatest passages found:\n{found}\n\n"
            "Decide the next step. Break multi-part questions into one sub-question per search. "
            "Use search_docs for the uploaded documents, search_web only for facts the "
            "documents cannot have, and answer once the passages cover every part "
            f"(you have {MAX_STEPS - len(state['searches'])} searches left). "
            "Never repeat a search.",
            trace,
            schema=_Plan,
            temperature=0,
        )
        trace.step("loop", "Plan", f"{p.action}: {p.query}" if p.action != "answer" else p.reason)
        return {"plan": p.model_dump()}

    def search(state: State) -> dict:
        p = state["plan"]
        hits = (
            web_search(p["query"], trace)
            if p["action"] == "search_web"
            else hybrid_search(p["query"], 3, trace)
        )
        have = {(s.get("id"), s.get("url")) for s in state["sources"]}
        new = [h for h in hits if (h.get("id"), h.get("url")) not in have]
        return {
            "sources": state["sources"] + new,
            "searches": state["searches"]
            + [{"tool": p["action"], "query": p["query"], "found": len(new)}],
        }

    def write(state: State) -> dict:
        return {"answer": answer(state["question"], state["sources"][:MAX_SOURCES], trace)}

    def route(state: State) -> str:
        if state["plan"]["action"] == "answer" or len(state["searches"]) >= MAX_STEPS:
            return "write"
        return "search"

    g = StateGraph(State)
    g.add_node("plan", plan)
    g.add_node("search", search)
    g.add_node("write", write)
    g.add_edge(START, "plan")
    g.add_conditional_edges("plan", route, {"search": "search", "write": "write"})
    g.add_edge("search", "plan")
    g.add_edge("write", END)
    return g.compile()


def run(question: str) -> dict:
    trace = Trace()
    trace.step("query", "Decompose", "planner splits the question into searches")
    final = build(trace).invoke(
        {"question": question, "sources": [], "searches": [], "plan": {}, "answer": ""},
        {"recursion_limit": 2 * MAX_STEPS + 4},
    )
    sources = final["sources"][:MAX_SOURCES]
    return result("agentic", final["answer"], sources, trace, searches=final["searches"])
