"""OmniRAG API. All routes live under /api so one domain can serve frontend + backend."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from fastapi import APIRouter, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from . import evaluation, jobs
from .architectures import ARCHITECTURES, graphrag, meta
from .config import settings
from .ingest import ingest_pdf
from .llm import LLMError
from .router import route, route_and_run
from .store import store

app = FastAPI(title="OmniRAG", version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_methods=["*"],
    allow_headers=["*"],
)
api = APIRouter(prefix="/api")


def _run_safe(arch: str, question: str) -> dict:
    try:
        return ARCHITECTURES[arch]["run"](question)
    except Exception as err:  # noqa: BLE001  one failing architecture shouldn't sink the rest
        return {"arch": arch, "error": str(err)[:400]}


@api.get("/health")
def health() -> dict:
    return {
        "ok": True,
        "model": settings.LLM_MODEL,
        "key_set": bool(settings.GEMINI_API_KEY),
        "web_search": bool(settings.TAVILY_API_KEY),
        "chunks": len(store.chunks),
    }


@api.get("/architectures")
def architectures() -> list[dict]:
    return meta()


# ---------- documents ----------
@api.get("/documents")
def documents() -> dict:
    return {"documents": store.documents(), "graph": graphrag.status()}


@api.post("/documents")
async def upload(files: list[UploadFile] = File(...)) -> dict:
    added, errors = [], []
    for f in files:
        name = Path(f.filename or "upload.pdf").name
        if not name.lower().endswith(".pdf"):
            errors.append(f"{name}: only PDF files are supported")
            continue
        try:
            added.append(ingest_pdf(name, await f.read()))
        except (ValueError, LLMError) as err:
            errors.append(f"{name}: {err}")
        except Exception as err:  # noqa: BLE001  corrupt PDFs raise many pypdf errors
            errors.append(f"{name}: could not read this PDF ({type(err).__name__})")
    return {"added": added, "errors": errors, **documents()}


@api.delete("/documents/{name}")
def delete(name: str) -> dict:
    if not store.remove_doc(name):
        raise HTTPException(404, f"No document named {name}")
    return documents()


# ---------- graph ----------
@api.post("/graph/build")
def build_graph() -> dict:
    if not store.chunks:
        raise HTTPException(400, "Upload documents first.")
    return jobs.running("graph") or jobs.start("graph", graphrag.build)


@api.get("/graph")
def graph(limit: int = 120) -> dict:
    return {"status": graphrag.status(), **graphrag.snapshot(limit)}


# ---------- asking ----------
class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)
    architectures: list[str] = Field(default_factory=lambda: list(ARCHITECTURES))


@api.post("/ask")
def ask(body: AskIn) -> dict:
    """Compare mode: run the chosen architectures side by side."""
    if not store.chunks:
        raise HTTPException(400, "Upload at least one PDF first.")
    archs = [a for a in body.architectures if a in ARCHITECTURES]
    if not archs:
        raise HTTPException(400, "Pick at least one architecture.")
    with ThreadPoolExecutor(settings.MAX_PARALLEL) as pool:
        results = list(pool.map(lambda a: _run_safe(a, body.question), archs))
    return {"question": body.question, "results": results}


class RouteIn(BaseModel):
    question: str = Field(min_length=2, max_length=2000)


@api.post("/auto")
def auto(body: RouteIn) -> dict:
    """Auto mode: the router picks one architecture and runs it."""
    if not store.chunks:
        raise HTTPException(400, "Upload at least one PDF first.")
    try:
        return route_and_run(body.question)
    except LLMError as err:
        raise HTTPException(502, str(err)) from err


@api.post("/route")
def route_only(body: RouteIn) -> dict:
    """Just the router's decision (the UI shows it, then calls /ask for that architecture)."""
    try:
        return route(body.question)
    except LLMError as err:
        raise HTTPException(502, str(err)) from err


# ---------- eval ----------
@api.get("/eval")
def eval_state() -> dict:
    return {"questions": evaluation.load_questions(), "last": evaluation.last_results()}


class QuestionsIn(BaseModel):
    questions: list[dict]


@api.put("/eval/questions")
def eval_save(body: QuestionsIn) -> dict:
    return {"questions": evaluation.save_questions(body.questions)}


@api.post("/eval/generate")
def eval_generate(n: int = 8) -> dict:
    try:
        return {"questions": evaluation.generate_questions(max(1, min(n, 15)))}
    except (ValueError, LLMError) as err:
        raise HTTPException(400, str(err)) from err


class EvalRunIn(BaseModel):
    architectures: list[str]


@api.post("/eval/run")
def eval_run(body: EvalRunIn) -> dict:
    archs = [a for a in body.architectures if a in ARCHITECTURES or a == "auto"]
    if not archs:
        raise HTTPException(400, "Pick at least one architecture.")
    return jobs.running("eval") or jobs.start("eval", lambda p: evaluation.run(archs, p))


@api.get("/jobs/{jid}")
def job(jid: str) -> dict:
    if jid not in jobs.JOBS:
        raise HTTPException(404, "Unknown job")
    return jobs.JOBS[jid]


app.include_router(api)
