"""7. GraphRAG: an LLM reads every chunk once and extracts entities and relations.
The graph is split into communities, and each community gets a summary.
  Local search  (specific questions): find matching entities, walk their neighbours,
                                      answer from those facts + their source chunks.
  Global search (whole-collection):   map over community summaries, reduce to one answer."""

import re
from collections import Counter
from typing import Callable

import networkx as nx
import numpy as np
from pydantic import BaseModel

from .. import llm
from ..llm import Trace
from ..store import store
from .base import ANSWER_SYSTEM, answer, as_source, result

BATCH = 6
MAX_COMMUNITIES = 30
GLOBAL_HINTS = re.compile(
    r"\b(main|key|overall|common|recurring)\s+(themes?|topics?|ideas?|points?)\b|"
    r"\b(summari[sz]e|summary|overview|across (all|the) (documents|files))\b|"
    r"\bwhat (is|are) (this|these|the) (document|documents|pdfs?|files?) about\b",
    re.I,
)


class _Entity(BaseModel):
    name: str
    type: str
    description: str


class _Relation(BaseModel):
    source: str
    target: str
    relation: str


class _Extraction(BaseModel):
    entities: list[_Entity]
    relations: list[_Relation]


class _Summary(BaseModel):
    title: str
    summary: str


class _Partial(BaseModel):
    relevance: int
    points: str


def _key(name: str) -> str:
    return re.sub(r"\s+", " ", name.strip().lower())


# ---------------- indexing ----------------
def build(progress: Callable[[str, float], None] = lambda *_: None) -> dict:
    chunks = list(store.chunks)
    if not chunks:
        raise ValueError("Upload documents before building the graph.")
    trace = Trace()
    entities: dict[str, dict] = {}
    edges: dict[tuple[str, str], str] = {}

    batches = [chunks[i : i + BATCH] for i in range(0, len(chunks), BATCH)]
    for bi, batch in enumerate(batches):
        progress(f"Extracting entities: batch {bi + 1}/{len(batches)}", 0.75 * bi / len(batches))
        text = "\n\n".join(f"<chunk id={c['id']}>\n{c['text']}\n</chunk>" for c in batch)
        ex = llm.generate(
            "Extract the important entities (people, organisations, concepts, methods, "
            "products, places, events) and the relations between them from these chunks. "
            "Use short canonical names; describe each entity in one sentence.\n\n" + text,
            trace,
            schema=_Extraction,
            temperature=0,
        )
        ids = [c["id"] for c in batch]
        for e in ex.entities:
            k = _key(e.name)
            if not k:
                continue
            ent = entities.setdefault(
                k, {"name": e.name.strip(), "type": e.type, "description": e.description, "chunks": []}
            )
            if len(ent["description"]) < 400 and e.description not in ent["description"]:
                ent["description"] = (ent["description"] + " " + e.description).strip()
            ent["chunks"] = sorted(set(ent["chunks"]) | set(ids))
        for r in ex.relations:
            a, b = _key(r.source), _key(r.target)
            if a in entities and b in entities and a != b:
                edges[(a, b)] = r.relation

    g = nx.Graph()
    g.add_nodes_from(entities)
    g.add_edges_from(edges)
    comms = [c for c in nx.community.louvain_communities(g, seed=42) if len(c) >= 2]
    comms = sorted(comms, key=len, reverse=True)[:MAX_COMMUNITIES]

    communities = []
    for ci, members in enumerate(comms):
        progress(f"Summarising community {ci + 1}/{len(comms)}", 0.75 + 0.2 * ci / max(len(comms), 1))
        facts = "\n".join(f"- {entities[m]['name']}: {entities[m]['description']}" for m in members)
        rels = "\n".join(
            f"- {entities[a]['name']} --{rel}--> {entities[b]['name']}"
            for (a, b), rel in edges.items()
            if a in members and b in members
        )
        s = llm.generate(
            "Write a title and a 3-5 sentence summary of this group of related entities, "
            f"as a report section.\n\nEntities:\n{facts}\n\nRelations:\n{rels or '- none'}",
            trace,
            schema=_Summary,
            temperature=0,
        )
        communities.append(
            {"id": ci, "title": s.title, "summary": s.summary, "entities": sorted(members)}
        )

    progress("Embedding entities", 0.97)
    keys = list(entities)
    emb = llm.embed([f"{entities[k]['name']}: {entities[k]['description']}" for k in keys], trace)
    graph = {
        "entities": entities,
        "edges": [[a, b, r] for (a, b), r in edges.items()],
        "communities": communities,
        "entity_keys": keys,
        "entity_emb": np.round(emb, 5).tolist(),
        "build": {"llm_calls": trace.llm_calls, "tokens": trace.tokens_in + trace.tokens_out},
    }
    store.set_graph(graph)
    progress("Done", 1.0)
    return status()


def status() -> dict:
    g = store.graph
    if not g:
        return {"built": False}
    return {
        "built": True,
        "entities": len(g["entities"]),
        "relations": len(g["edges"]),
        "communities": len(g["communities"]),
        "build": g.get("build", {}),
    }


def snapshot(limit: int = 120) -> dict:
    """The most-connected part of the graph, for drawing in the UI."""
    g = store.graph
    if not g:
        return {"nodes": [], "links": []}
    deg = Counter()
    for a, b, _ in g["edges"]:
        deg[a] += 1
        deg[b] += 1
    keep = {k for k, _ in deg.most_common(limit)}
    comm_of = {e: c["id"] for c in g["communities"] for e in c["entities"]}
    return {
        "nodes": [
            {"id": k, "name": g["entities"][k]["name"], "type": g["entities"][k]["type"],
             "degree": deg[k], "community": comm_of.get(k, -1)}
            for k in keep
        ],
        "links": [{"source": a, "target": b, "relation": r} for a, b, r in g["edges"]
                  if a in keep and b in keep],
    }


# ---------------- querying ----------------
def _local(question: str, trace: Trace) -> dict:
    g = store.graph
    qvec = llm.embed([question], trace, query=True)[0]
    sims = np.asarray(g["entity_emb"], dtype=np.float32) @ qvec
    top = [g["entity_keys"][i] for i in np.argsort(-sims)[:6]]
    neigh: list[str] = []
    for a, b, _ in g["edges"]:
        if a in top and b not in top:
            neigh.append(b)
        elif b in top and a not in top:
            neigh.append(a)
    scope = top + [n for n, _ in Counter(neigh).most_common(10)]
    ents = g["entities"]
    trace.step(
        "retrieval",
        "Entity match + 1-hop walk",
        f"matched {', '.join(ents[k]['name'] for k in top[:4])}; {len(scope)} entities in scope",
    )
    facts = "\n".join(f"- {ents[k]['name']} ({ents[k]['type']}): {ents[k]['description']}" for k in scope)
    rels = "\n".join(
        f"- {ents[a]['name']} --{r}--> {ents[b]['name']}"
        for a, b, r in g["edges"]
        if a in scope and b in scope
    )
    votes = Counter(cid for k in top for cid in ents[k]["chunks"])
    sources = []
    for cid, n in votes.most_common(4):
        c = store.get(cid)
        if c:
            sources.append(as_source(c, n, origin="doc"))
    trace.step("retrieval", "Source chunks", f"{len(sources)} chunks linked to the top entities")
    note = f"Knowledge-graph facts (use them, cite chunks where possible):\n{facts}\n\nRelations:\n{rels}"
    ans = answer(question, sources, trace, note=note)
    return result("graphrag", ans, sources, trace, mode="local", entities=[ents[k]["name"] for k in top])


def _global(question: str, trace: Trace) -> dict:
    comms = store.graph["communities"]
    trace.step("retrieval", "Global search", f"map over {len(comms)} community summaries")
    partials = []
    for i in range(0, len(comms), 8):
        batch = comms[i : i + 8]
        text = "\n\n".join(f"## {c['title']}\n{c['summary']}" for c in batch)
        p = llm.generate(
            f"Question: {question}\n\nReport sections:\n{text}\n\n"
            "Give the points from these sections that help answer the question, and rate their "
            "relevance from 0 (none) to 10.",
            trace,
            schema=_Partial,
            temperature=0,
        )
        if p.relevance > 0:
            partials.append((p.relevance, p.points, batch))
    partials.sort(key=lambda x: -x[0])
    trace.step("generation", "Map", f"{len(partials)} useful partial answers")
    sources = [
        {"id": None, "doc": "community: " + c["title"], "page": None, "text": c["summary"],
         "score": rel, "origin": "graph"}
        for rel, _pts, batch in partials[:3] for c in batch
    ][:8]
    if not partials:
        return result("graphrag", "The documents don't cover this.", [], trace, mode="global")
    ans = llm.generate(
        f"Question: {question}\n\nPartial answers, most relevant first:\n"
        + "\n\n".join(f"(relevance {r}) {pts}" for r, pts, _ in partials[:5])
        + "\n\nCombine them into one well-organised answer.",
        trace,
        system=ANSWER_SYSTEM.replace("Cite every claim with the source number in square brackets, like [1] or [2][3]. ", ""),
    )
    trace.step("generation", "Reduce", "partial answers merged")
    return result("graphrag", ans, sources, trace, mode="global")


def run(question: str) -> dict:
    trace = Trace()
    if not store.graph:
        trace.step("retrieval", "No graph", "build the knowledge graph first (Documents panel)")
        return result(
            "graphrag",
            "The knowledge graph hasn't been built yet. Click 'Build graph' in the Documents panel.",
            [], trace, mode="none",
        )
    mode = "global" if GLOBAL_HINTS.search(question) else "local"
    trace.step("query", "Pick search mode", f"{mode} search")
    return _global(question, trace) if mode == "global" else _local(question, trace)
