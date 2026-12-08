"""3. HyDE (Hypothetical Document Embeddings): write a fake answer passage first,
then search with that passage's embedding instead of the short question's."""

from .. import llm
from ..config import settings
from ..llm import Trace
from .base import answer, result, vector_search


def run(question: str) -> dict:
    trace = Trace()
    hypo = llm.generate(
        "Write a short passage (4-6 sentences) that would answer this question, in the style "
        "of a document or textbook. Plausible detail is fine; it is only used for searching.\n\n"
        f"Question: {question}",
        trace,
        temperature=0.7,
    )
    trace.step("query", "Hypothetical document", hypo[:400])
    sources = vector_search(hypo, settings.TOP_K, trace, label="Search with HyDE embedding")
    return result("hyde", answer(question, sources, trace), sources, trace, hypothetical=hypo)
