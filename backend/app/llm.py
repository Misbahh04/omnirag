"""Gemini wrapper. Every call is recorded on a Trace so the UI can show
how many LLM calls, tokens and milliseconds each architecture spent."""

import json
import re
import threading
import time
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from google import genai
from google.genai import types

from .config import settings

# Pipeline stages, in order. The UI draws one box per stage.
STAGES = ["query", "retrieval", "check_retrieval", "generation", "check_answer", "loop"]


@dataclass
class Trace:
    steps: list[dict] = field(default_factory=list)
    llm_calls: int = 0
    embed_calls: int = 0
    web_calls: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    started: float = field(default_factory=time.perf_counter)
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def step(self, stage: str, name: str, detail: str = "", **data: Any) -> None:
        with self._lock:
            self.steps.append(
                {
                    "stage": stage,
                    "name": name,
                    "detail": detail,
                    "at_ms": round((time.perf_counter() - self.started) * 1000),
                    **({"data": data} if data else {}),
                }
            )

    def summary(self) -> dict:
        return {
            "steps": self.steps,
            "stages_used": sorted({s["stage"] for s in self.steps}, key=STAGES.index),
            "llm_calls": self.llm_calls,
            "embed_calls": self.embed_calls,
            "web_calls": self.web_calls,
            "tokens_in": self.tokens_in,
            "tokens_out": self.tokens_out,
            "latency_ms": round((time.perf_counter() - self.started) * 1000),
        }


class LLMError(RuntimeError):
    pass


_client: genai.Client | None = None
_client_lock = threading.Lock()


def client() -> genai.Client:
    # Locked: if two threads each built a Client, the discarded one would be garbage
    # collected and close the HTTP connection the other thread is still using.
    global _client
    with _client_lock:
        if _client is None:
            if not settings.GEMINI_API_KEY:
                raise LLMError("GEMINI_API_KEY is not set. Add it to backend/.env.")
            _client = genai.Client(api_key=settings.GEMINI_API_KEY)
        return _client


def _retryable(err: Exception) -> bool:
    msg = str(err)
    return any(code in msg for code in ("429", "500", "503", "UNAVAILABLE", "RESOURCE_EXHAUSTED"))


def _is_rate_limit(err: Exception) -> bool:
    msg = str(err)
    return "429" in msg or "RESOURCE_EXHAUSTED" in msg


def _retry_delay(err: Exception) -> float:
    """Gemini's 429 body says how long to wait, e.g. 'retryDelay': '17s'."""
    m = re.search(r"retryDelay['\"]?\s*[:=]\s*['\"]?(\d+(?:\.\d+)?)s", str(err))
    return min(float(m.group(1)) + 1, 60) if m else 20.0


# Caps simultaneous Gemini calls across all threads, to stay under per-minute limits.
_slots = threading.BoundedSemaphore(settings.MAX_CONCURRENT_LLM)


def generate(
    prompt: str,
    trace: Trace | None = None,
    *,
    system: str | None = None,
    schema: Any = None,
    temperature: float = 0.2,
) -> Any:
    """Return text, or parsed JSON when a schema (pydantic model or dict) is given."""
    config = types.GenerateContentConfig(temperature=temperature, system_instruction=system)
    if schema is not None:
        config.response_mime_type = "application/json"
        config.response_schema = schema

    models = [settings.LLM_MODEL, settings.LLM_FALLBACK_MODEL]
    last: Exception | None = None
    overloads = 0
    for attempt in range(6):
        # 503 (overloaded): alternate to the fallback model at once.
        # 429 (rate limit): stay on the model and wait the delay Google asks for.
        model = models[overloads % 2]
        try:
            with _slots:
                resp = client().models.generate_content(model=model, contents=prompt, config=config)
            if trace is not None:
                with trace._lock:
                    trace.llm_calls += 1
                    u = resp.usage_metadata
                    if u:
                        trace.tokens_in += u.prompt_token_count or 0
                        trace.tokens_out += (u.candidates_token_count or 0) + (
                            u.thoughts_token_count or 0
                        )
            if schema is None:
                return (resp.text or "").strip()
            if resp.parsed is not None:
                return resp.parsed
            return json.loads(resp.text or "{}")
        except Exception as err:  # noqa: BLE001
            last = err
            if not _retryable(err):
                break
            if _is_rate_limit(err):
                time.sleep(_retry_delay(err))
            else:
                overloads += 1
                time.sleep(min(2**attempt, 8))
    if last is not None and _is_rate_limit(last):
        raise LLMError(
            "Gemini rate limit reached (free tier allows a limited number of requests per "
            "minute). Wait a minute and try again, or run fewer architectures at once."
        )
    raise LLMError(f"Gemini call failed: {last}")


def embed(texts: list[str], trace: Trace | None = None, *, query: bool = False) -> np.ndarray:
    """Embed texts in batches; returns L2-normalised float32 rows."""
    task = "RETRIEVAL_QUERY" if query else "RETRIEVAL_DOCUMENT"
    out: list[list[float]] = []
    for i in range(0, len(texts), 100):
        batch = texts[i : i + 100]
        for attempt in range(5):
            try:
                resp = client().models.embed_content(
                    model=settings.EMBED_MODEL,
                    contents=batch,
                    config=types.EmbedContentConfig(
                        task_type=task, output_dimensionality=settings.EMBED_DIM
                    ),
                )
                out.extend(e.values for e in resp.embeddings)
                break
            except Exception as err:  # noqa: BLE001
                if attempt == 4 or not _retryable(err):
                    raise LLMError(f"Embedding failed: {err}") from err
                time.sleep(_retry_delay(err) if _is_rate_limit(err) else min(2**attempt, 8))
        if trace is not None:
            with trace._lock:
                trace.embed_calls += 1
    arr = np.asarray(out, dtype=np.float32)
    if arr.size == 0:
        return arr.reshape(0, settings.EMBED_DIM)
    return arr / np.linalg.norm(arr, axis=1, keepdims=True).clip(min=1e-9)
