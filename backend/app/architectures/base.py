"""Building blocks shared by the architectures: search, rerank, web search, answer."""

import httpx
from pydantic import BaseModel

from .. import llm
from ..config import settings
from ..llm import Trace
from ..store import store

ANSWER_SYSTEM = (
    "You answer questions using only the numbered sources given. "
    "Cite every claim with the source number in square brackets, like [1] or [2][3]. "
    "If the sources do not contain the answer, say so plainly instead of guessing. "
    "Be concise: a short paragraph or a few bullet points."
)


def as_source(chunk: dict, score: float, origin: str = "doc") -> dict:
    return {
        "id": chunk.get("id"),
        "doc": chunk.get("doc", ""),
        "page": chunk.get("page"),
        "text": chunk["text"],
        "score": round(float(score), 4),
        "origin": origin,
        **({"url": chunk["url"]} if chunk.get("url") else {}),
    }


def vector_search(query: str, k: int, trace: Trace, *, label: str = "Vector search") -> list[dict]:
    qvec = llm.embed([query], trace, query=True)[0]
    hits = store.vector_search(qvec, k)
    trace.step("retrieval", label, f"top {len(hits)} chunks by cosine similarity")
    return [as_source(c, s) for c, s in hits]


def hybrid_search(query: str, k: int, trace: Trace) -> list[dict]:
    """Vector + BM25 keyword search, merged with Reciprocal Rank Fusion (k=60)."""
    qvec = llm.embed([query], trace, query=True)[0]
    vec = store.vector_search(qvec, k)
    kw = store.keyword_search(query, k)
    fused: dict[int, list] = {}
    for hits in (vec, kw):
        for rank, (c, _s) in enumerate(hits):
            entry = fused.setdefault(c["id"], [c, 0.0])
            entry[1] += 1.0 / (60 + rank + 1)
    ranked = sorted(fused.values(), key=lambda e: -e[1])[:k]
    trace.step(
        "retrieval",
        "Hybrid search",
        f"{len(vec)} vector + {len(kw)} keyword hits, fused with RRF into {len(ranked)}",
    )
    return [as_source(c, s) for c, s in ranked]


class _Ranking(BaseModel):
    ranked_ids: list[int]


def rerank(query: str, sources: list[dict], top: int, trace: Trace) -> list[dict]:
    """Listwise rerank by the LLM (stands in for a cross-encoder, keeps the deploy small)."""
    if len(sources) <= top:
        return sources
    listing = "\n\n".join(f"[{i}] {s['text'][:600]}" for i, s in enumerate(sources))
    out = llm.generate(
        f"Question: {query}\n\nPassages:\n{listing}\n\n"
        f"Return the ids of the {top} passages most useful for answering the question, "
        "best first.",
        trace,
        schema=_Ranking,
        temperature=0,
    )
    ids = [i for i in out.ranked_ids if 0 <= i < len(sources)]
    seen: set[int] = set()
    picked = [sources[i] for i in ids if not (i in seen or seen.add(i))][:top]
    if len(picked) < top:  # model returned too few: top up in original order
        picked += [s for j, s in enumerate(sources) if j not in seen][: top - len(picked)]
    trace.step("retrieval", "Rerank", f"LLM reranked {len(sources)} passages, kept {len(picked)}")
    return picked


def web_search(query: str, trace: Trace, k: int = 3) -> list[dict]:
    if not settings.TAVILY_API_KEY:
        trace.step("retrieval", "Web search skipped", "no TAVILY_API_KEY set")
        return []
    try:
        r = httpx.post(
            "https://api.tavily.com/search",
            json={"query": query, "max_results": k, "search_depth": "basic"},
            headers={"Authorization": f"Bearer {settings.TAVILY_API_KEY}"},
            timeout=20,
        )
        r.raise_for_status()
        results = r.json().get("results", [])
    except httpx.HTTPError as err:
        trace.step("retrieval", "Web search failed", str(err)[:160])
        return []
    with trace._lock:
        trace.web_calls += 1
    trace.step("retrieval", "Web search", f"{len(results)} web results")
    return [
        as_source(
            {"text": x.get("content", ""), "doc": x.get("title", "web"), "url": x.get("url")},
            x.get("score", 0),
            origin="web",
        )
        for x in results
    ]


def numbered(sources: list[dict]) -> str:
    parts = []
    for i, s in enumerate(sources, start=1):
        where = s["url"] if s.get("url") else f"{s['doc']} p.{s['page']}"
        parts.append(f"[{i}] ({where})\n{s['text']}")
    return "\n\n".join(parts)


def answer(question: str, sources: list[dict], trace: Trace, *, note: str = "") -> str:
    if not sources:
        trace.step("generation", "Answer", "no sources: declined to answer")
        return "I couldn't find anything in the documents about this."
    text = llm.generate(
        f"Sources:\n{numbered(sources)}\n\nQuestion: {question}\n{note}",
        trace,
        system=ANSWER_SYSTEM,
    )
    trace.step("generation", "Answer", f"written from {len(sources)} sources")
    return text


def result(arch: str, ans: str, sources: list[dict], trace: Trace, **extra) -> dict:
    return {"arch": arch, "answer": ans, "sources": sources, "trace": trace.summary(), **extra}
