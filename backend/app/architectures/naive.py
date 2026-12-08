"""1. Naive RAG: embed the question, take the top-k chunks, answer. One LLM call."""

from ..config import settings
from ..llm import Trace
from .base import answer, result, vector_search


def run(question: str) -> dict:
    trace = Trace()
    sources = vector_search(question, settings.TOP_K, trace)
    return result("naive", answer(question, sources, trace), sources, trace)
