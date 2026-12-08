# OmniRAG

**Seven RAG architectures on the same documents: compare them side by side, let a router pick the right one per question, and score them all on a test set.**

Upload PDFs once, then ask a question. OmniRAG runs Naive RAG, Advanced RAG, HyDE, Corrective RAG, Self-RAG, Agentic RAG and GraphRAG against the same index and shows, for each one, the answer with clickable citations, which pipeline stages it used, how many LLM calls and tokens it spent, how long it took, and a step-by-step trace.

Every architecture is Naive RAG with one weakness fixed, so the interesting part is seeing *what each fix costs* and *when it actually helps*.

## The seven architectures

| # | Architecture | Fixes | How it works here | LLM calls |
|---|---|---|---|---|
| 1 | **Naive RAG** | The baseline | Embed question → top-4 chunks by cosine similarity → answer | 1 |
| 2 | **Advanced RAG** | Finding the right chunks | LLM query rewrite → hybrid search (vector + BM25, fused with Reciprocal Rank Fusion) → LLM rerank → answer | 3 |
| 3 | **HyDE** | Vague or short questions | Write a hypothetical answer passage → search with *its* embedding → answer | 2 |
| 4 | **Corrective RAG (CRAG)** | Bad retrieval reaching the LLM | Grade each retrieved chunk relevant / partial / irrelevant → *correct*: keep the relevant ones; *ambiguous* or *incorrect*: fall back to web search (Tavily), or decline | 2 |
| 5 | **Self-RAG** (judge version) | Unsupported claims | Answer → check every sentence against the sources → if any are unsupported, rewrite keeping only supported claims and re-check | 2–4 |
| 6 | **Agentic RAG** | Questions that need several searches | A **LangGraph** loop: a planner picks the next sub-question and tool (documents or web) until it has enough, up to 4 searches, then answers | 3–6 |
| 7 | **GraphRAG** | Connections and whole-collection themes | Indexing: the LLM extracts entities and relations from every chunk, NetworkX builds the graph, Louvain finds communities, each community gets a summary. *Local search*: match entities, walk 1 hop, answer from facts + linked chunks. *Global search*: map over community summaries, reduce | 2–5 per question |

**Auto mode ("The Multiplex")**: one cheap LLM call classifies the question and routes it to the architecture that suits it, with the reason shown. Its cost is added to the totals.

## Features

- **Compare**: run any subset of the seven in parallel; each card fills in as soon as it finishes, and the page shows which was fastest and which used the fewest tokens.
- **Pipeline view**: every card highlights the stages it actually used: Query → Find → Grade → Write → Verify → Loop.
- **Trace**: every step with its timing (query rewrite text, grader verdicts, planner decisions, critique results).
- **Citations**: `[n]` markers in answers are buttons that open the exact chunk (file and page) or web result.
- **Eval**: generate test questions from your own documents (facts, vague, multi-part, themes, and one the documents *don't* answer), or write your own. Run any architectures plus Auto on them; an LLM judge scores **correctness** and **faithfulness**, next to average calls, tokens and latency.
- **Graph**: an interactive view of the knowledge graph GraphRAG built, coloured by community.

## Stack

- **Backend**: Python 3.12, FastAPI, Google Gemini (`gemini-3.5-flash-lite`, falls back to `gemini-3.5-flash` when overloaded; `gemini-embedding-001` at 768 dimensions), NumPy vector search, `rank-bm25`, NetworkX, LangGraph.
- **Frontend**: React 19, TypeScript, Vite, Tailwind CSS 4. The graph layout is a small hand-written force simulation, with no chart library.
- No PyTorch and no local models: embeddings, reranking and judging all go through the Gemini API, so the install is small.

## Run it locally

**Backend**

```powershell
cd backend
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
copy .env.example .env      # then put your key from https://aistudio.google.com/apikey in .env
uvicorn app.main:app --reload --port 8000
```

**Frontend** (second terminal)

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173, upload a few PDFs, and click **Build graph** if you want GraphRAG.

Optional: set `TAVILY_API_KEY` in `backend/.env` to let CRAG and Agentic RAG search the web. Without it they say when the documents don't cover something instead of searching.

## Project layout

```
backend/app/
  main.py              API routes (all under /api)
  llm.py               Gemini wrapper; every call is recorded on a Trace (calls, tokens, timing)
  store.py             chunks + embeddings + BM25 index + graph, saved to data/
  ingest.py            PDF → page text → ~900-char overlapping chunks → embeddings
  router.py            Auto mode
  evaluation.py        question generation, runs, LLM judge
  jobs.py              background jobs with progress (graph build, eval)
  architectures/       one file per architecture + shared building blocks (base.py)
frontend/src/
  components/          Compare, Auto, Eval and Graph pages, result cards, pipeline strip
```

## API

| Method | Path | What it does |
|---|---|---|
| `GET` | `/api/health` | model, whether the key and web search are set |
| `GET` `POST` `DELETE` | `/api/documents` | list, upload (multipart `files`), remove |
| `POST` | `/api/graph/build` | start the GraphRAG index build (returns a job) |
| `POST` | `/api/ask` | `{question, architectures}` → one result per architecture |
| `POST` | `/api/route` · `/api/auto` | router decision only · route and run |
| `GET` `PUT` | `/api/eval` · `/api/eval/questions` | eval questions and last results |
| `POST` | `/api/eval/generate` · `/api/eval/run` | write questions from the documents · start a run (job) |
| `GET` | `/api/jobs/{id}` | progress of a background job |

## Notes and limits

- On a free Gemini key, a full eval (8 questions × 8 runs, plus judge calls) hits the per-minute request limit. The client caps simultaneous calls (`MAX_CONCURRENT_LLM`, default 3) and, on a 429, waits the delay Gemini asks for before retrying, so runs are slower but finish. On an overload (503) it switches to the fallback model instead.
- Costs and latency depend heavily on Gemini's load at the time; the eval table is the fair comparison because every architecture runs on the same questions at the same time.
- GraphRAG indexing makes one LLM call per 6 chunks plus one per community, so it is the expensive part. The graph is cleared when documents change.
- Self-RAG here is the *judge* variant (a second LLM call checks the answer), not the original fine-tuned model with reflection tokens.
- Reranking uses the LLM instead of a cross-encoder to keep the install free of PyTorch.
- The index lives in `data/` on disk and the background jobs run in-process, so it suits a normal server (local, Render, Railway, Fly). A serverless host such as Vercel would lose uploads between requests and stop the background jobs.

Built from my study notes, the *RAG Architectures Story Guide*: same seven designs, same colours.
