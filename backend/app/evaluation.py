"""Eval: a question set with expected answers, run against every architecture and
scored by an LLM judge for correctness and faithfulness, plus calls/tokens/latency."""

import json
import random
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Callable, Literal

from pydantic import BaseModel

from . import llm
from .architectures import ARCHITECTURES
from .architectures.base import numbered
from .config import settings
from .router import route_and_run
from .store import store

Q_PATH = settings.DATA_DIR / "eval_questions.json"
R_PATH = settings.DATA_DIR / "eval_results.json"


def load_questions() -> list[dict]:
    return json.loads(Q_PATH.read_text(encoding="utf-8")) if Q_PATH.exists() else []


def save_questions(qs: list[dict]) -> list[dict]:
    clean = [
        {"id": q.get("id") or uuid.uuid4().hex[:8], "question": q["question"].strip(),
         "expected": q.get("expected", "").strip(), "kind": q.get("kind", "custom")}
        for q in qs if q.get("question", "").strip()
    ]
    Q_PATH.write_text(json.dumps(clean, indent=2, ensure_ascii=False), encoding="utf-8")
    return clean


def last_results() -> dict | None:
    return json.loads(R_PATH.read_text(encoding="utf-8")) if R_PATH.exists() else None


class _QA(BaseModel):
    question: str
    expected: str
    kind: Literal["fact", "vague", "multi_part", "theme", "not_covered"]


class _QAs(BaseModel):
    items: list[_QA]


def generate_questions(n: int = 8) -> list[dict]:
    if not store.chunks:
        raise ValueError("Upload documents first.")
    sample = random.sample(store.chunks, min(10, len(store.chunks)))
    text = "\n\n".join(f"<{c['doc']} p.{c['page']}>\n{c['text']}" for c in sample)
    out = llm.generate(
        f"Write {n} test questions about these document excerpts, with the expected answer for "
        "each (1-2 sentences). Mix the kinds: specific facts, vague/conceptual questions worded "
        "unlike the text, multi-part questions that combine two excerpts, one question about the "
        "overall themes, and one question the excerpts do NOT answer (expected: 'Not covered').\n\n"
        + text,
        schema=_QAs,
        temperature=0.6,
    )
    return save_questions(load_questions() + [q.model_dump() for q in out.items[:n]])


class _Judgement(BaseModel):
    correctness: float
    faithfulness: float
    note: str


def judge(q: dict, res: dict) -> dict:
    j = llm.generate(
        f"Question: {q['question']}\nExpected answer: {q['expected'] or '(none given)'}\n\n"
        f"Sources the system used:\n{numbered(res['sources'])[:6000] or '(none)'}\n\n"
        f"System answer:\n{res['answer']}\n\n"
        "Score from 0 to 1: correctness (does it match the expected answer's meaning; if the "
        "expected is 'Not covered', saying the documents don't cover it is correct) and "
        "faithfulness (is every claim supported by the sources shown). One-line note.",
        schema=_Judgement,
        temperature=0,
    )
    return {"correctness": max(0.0, min(1.0, j.correctness)),
            "faithfulness": max(0.0, min(1.0, j.faithfulness)), "note": j.note}


def run(archs: list[str], progress: Callable[[str, float], None]) -> dict:
    qs = load_questions()
    if not qs:
        raise ValueError("Add or generate some eval questions first.")
    tasks = [(q, a) for q in qs for a in archs]
    rows: list[dict] = []

    def one(task: tuple[dict, str]) -> dict:
        q, a = task
        try:
            res = route_and_run(q["question"]) if a == "auto" else ARCHITECTURES[a]["run"](q["question"])
            score = judge(q, res)
            t = res["trace"]
            return {"qid": q["id"], "arch": a, "answer": res["answer"], **score,
                    "routed_to": res.get("routed", {}).get("arch"),
                    "llm_calls": t["llm_calls"], "tokens": t["tokens_in"] + t["tokens_out"],
                    "latency_ms": t["latency_ms"]}
        except Exception as err:  # noqa: BLE001
            return {"qid": q["id"], "arch": a, "error": str(err)[:300]}

    with ThreadPoolExecutor(settings.MAX_PARALLEL) as pool:
        futures = [pool.submit(one, t) for t in tasks]
        for i, fut in enumerate(as_completed(futures)):
            rows.append(fut.result())
            progress(f"Scored {i + 1}/{len(tasks)}", (i + 1) / len(tasks))

    summary = []
    for a in archs:
        ok = [r for r in rows if r["arch"] == a and "error" not in r]
        n = len(ok) or 1
        summary.append({
            "arch": a,
            "runs": len(ok),
            "errors": sum(1 for r in rows if r["arch"] == a and "error" in r),
            "correctness": round(sum(r["correctness"] for r in ok) / n, 3),
            "faithfulness": round(sum(r["faithfulness"] for r in ok) / n, 3),
            "avg_llm_calls": round(sum(r["llm_calls"] for r in ok) / n, 1),
            "avg_tokens": round(sum(r["tokens"] for r in ok) / n),
            "avg_latency_ms": round(sum(r["latency_ms"] for r in ok) / n),
        })
    out = {"questions": qs, "summary": summary, "rows": rows}
    R_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    return out
