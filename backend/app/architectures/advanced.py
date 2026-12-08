"""2. Advanced RAG: rewrite the query, hybrid search (vector + BM25), rerank, answer."""

from .. import llm
from ..config import settings
from ..llm import Trace
from .base import answer, hybrid_search, rerank, result


def run(question: str) -> dict:
    trace = Trace()
    rewritten = llm.generate(
        "Rewrite this question as a precise search query for a document index. "
        "Expand abbreviations and add the key terms a matching passage would contain. "
        f"Return only the query.\n\nQuestion: {question}",
        trace,
        temperature=0,
    )
    trace.step("query", "Query rewrite", rewritten)
    candidates = hybrid_search(rewritten, settings.TOP_K * 3, trace)
    sources = rerank(question, candidates, settings.TOP_K, trace)
    return result("advanced", answer(question, sources, trace), sources, trace, rewritten=rewritten)
