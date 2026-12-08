"""The index: chunks, their embeddings, a BM25 keyword index and the GraphRAG graph.
Everything is kept in memory and saved to DATA_DIR as JSON + .npy files."""

import json
import re
import threading
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi

from .config import settings

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOPWORDS = set(
    "a an the and or of to in on for with by is are was were be been it this that as at from "
    "what which who how why when where do does did can could should would will i you we they".split()
)


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOPWORDS]


class Store:
    def __init__(self, data_dir: Path):
        self.dir = data_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "uploads").mkdir(exist_ok=True)
        self.lock = threading.RLock()
        self.chunks: list[dict] = []
        self.emb = np.zeros((0, settings.EMBED_DIM), dtype=np.float32)
        self.bm25: BM25Okapi | None = None
        self.graph: dict = {}
        self.load()

    # ---------- persistence ----------
    def load(self) -> None:
        cpath, epath, gpath = self._paths()
        if cpath.exists() and epath.exists():
            self.chunks = json.loads(cpath.read_text(encoding="utf-8"))
            self.emb = np.load(epath)
        if gpath.exists():
            self.graph = json.loads(gpath.read_text(encoding="utf-8"))
        self._rebuild_bm25()

    def save(self) -> None:
        cpath, epath, gpath = self._paths()
        cpath.write_text(json.dumps(self.chunks, ensure_ascii=False), encoding="utf-8")
        np.save(epath, self.emb)
        if self.graph:
            gpath.write_text(json.dumps(self.graph, ensure_ascii=False), encoding="utf-8")
        elif gpath.exists():
            gpath.unlink()

    def _paths(self) -> tuple[Path, Path, Path]:
        return self.dir / "chunks.json", self.dir / "embeddings.npy", self.dir / "graph.json"

    def _rebuild_bm25(self) -> None:
        corpus = [tokenize(c["text"]) for c in self.chunks]
        self.bm25 = BM25Okapi(corpus) if corpus else None

    # ---------- edits ----------
    def add(self, chunks: list[dict], emb: np.ndarray) -> None:
        with self.lock:
            next_id = max((c["id"] for c in self.chunks), default=-1) + 1
            for i, c in enumerate(chunks):
                c["id"] = next_id + i
            self.chunks.extend(chunks)
            self.emb = np.vstack([self.emb, emb]) if len(self.emb) else emb
            self.graph = {}  # graph is stale once documents change
            self._rebuild_bm25()
            self.save()

    def remove_doc(self, doc: str) -> int:
        with self.lock:
            keep = [i for i, c in enumerate(self.chunks) if c["doc"] != doc]
            removed = len(self.chunks) - len(keep)
            self.chunks = [self.chunks[i] for i in keep]
            self.emb = self.emb[keep] if keep else np.zeros((0, settings.EMBED_DIM), np.float32)
            self.graph = {}
            self._rebuild_bm25()
            self.save()
            pdf = self.dir / "uploads" / doc
            if pdf.exists():
                pdf.unlink()
            return removed

    def set_graph(self, graph: dict) -> None:
        with self.lock:
            self.graph = graph
            self.save()

    # ---------- reads ----------
    def documents(self) -> list[dict]:
        docs: dict[str, dict] = {}
        for c in self.chunks:
            d = docs.setdefault(c["doc"], {"name": c["doc"], "chunks": 0, "pages": set()})
            d["chunks"] += 1
            d["pages"].add(c["page"])
        return [
            {"name": d["name"], "chunks": d["chunks"], "pages": len(d["pages"])}
            for d in docs.values()
        ]

    def get(self, chunk_id: int) -> dict | None:
        for c in self.chunks:
            if c["id"] == chunk_id:
                return c
        return None

    def vector_search(self, qvec: np.ndarray, k: int) -> list[tuple[dict, float]]:
        if not len(self.chunks):
            return []
        scores = self.emb @ qvec.reshape(-1)
        idx = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in idx]

    def keyword_search(self, query: str, k: int) -> list[tuple[dict, float]]:
        if self.bm25 is None:
            return []
        scores = self.bm25.get_scores(tokenize(query))
        idx = np.argsort(-scores)[:k]
        return [(self.chunks[i], float(scores[i])) for i in idx if scores[i] > 0]


store = Store(settings.DATA_DIR)
