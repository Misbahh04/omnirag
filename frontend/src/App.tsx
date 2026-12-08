import { useEffect, useState } from "react";
import { api, type Arch, type Doc, type GraphStatus } from "./api";
import { AutoPage } from "./components/AutoPage";
import { ComparePage } from "./components/ComparePage";
import { DocumentsPanel } from "./components/DocumentsPanel";
import { EvalPage } from "./components/EvalPage";
import { GraphPage } from "./components/GraphPage";

const TABS = [
  { id: "compare", label: "Compare" },
  { id: "auto", label: "Auto" },
  { id: "eval", label: "Eval" },
  { id: "graph", label: "Graph" },
] as const;
type Tab = (typeof TABS)[number]["id"];

export default function App() {
  const [tab, setTab] = useState<Tab>("compare");
  const [archs, setArchs] = useState<Arch[]>([]);
  const [docs, setDocs] = useState<Doc[]>([]);
  const [graph, setGraph] = useState<GraphStatus>({ built: false });
  const [graphVersion, setGraphVersion] = useState(0);
  const [health, setHealth] = useState<{ model: string; key_set: boolean; web_search: boolean } | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    Promise.all([api.architectures(), api.documents(), api.health()])
      .then(([a, d, h]) => {
        setArchs(a);
        setDocs(d.documents);
        setGraph(d.graph);
        setHealth(h);
      })
      .catch((e) => setError(`Can't reach the backend: ${(e as Error).message}`));
  }, []);

  const hasDocs = docs.length > 0;

  return (
    <div className="flex min-h-full flex-col">
      <header className="bg-maroon text-[#fbeee0]">
        <div className="mx-auto flex max-w-[1500px] flex-wrap items-end justify-between gap-3 px-5 pt-4 pb-3">
          <div>
            <h1 className="font-display text-4xl leading-none font-extrabold text-gold">OmniRAG</h1>
            <p className="mt-1 text-sm text-[#e8cfc4]">
              Seven RAG architectures on the same documents: compare them, let a router choose, and
              score them.
            </p>
          </div>
          <nav className="flex gap-1" aria-label="Views">
            {TABS.map((t) => (
              <button
                key={t.id}
                type="button"
                onClick={() => setTab(t.id)}
                aria-current={tab === t.id ? "page" : undefined}
                className={`rounded-t-lg px-4 py-2 font-display text-[15px] font-bold transition ${
                  tab === t.id ? "bg-paper text-maroon" : "text-[#e8cfc4] hover:text-gold"
                }`}
              >
                {t.label}
              </button>
            ))}
          </nav>
        </div>
        <div className="bulbs" />
      </header>

      {error && (
        <p className="mx-5 mt-4 rounded-lg bg-red-50 p-3 text-sm text-red-800" role="alert">
          {error}. Start it with <code>uvicorn app.main:app --reload</code> inside <code>backend</code>.
        </p>
      )}
      {health && !health.key_set && (
        <p className="mx-5 mt-4 rounded-lg bg-amber-50 p-3 text-sm text-amber-900" role="alert">
          GEMINI_API_KEY is not set. Add it to <code>backend/.env</code> and restart the backend.
        </p>
      )}

      <main className="mx-auto grid w-full max-w-[1500px] flex-1 gap-6 px-5 py-5 lg:grid-cols-[260px_minmax(0,1fr)]">
        <DocumentsPanel
          docs={docs}
          graph={graph}
          onChange={(d, g) => {
            setDocs(d);
            setGraph(g);
            setGraphVersion((v) => v + 1);
          }}
        />
        <section className="min-w-0">
          {archs.length > 0 && (
            <>
              {tab === "compare" && <ComparePage archs={archs} hasDocs={hasDocs} />}
              {tab === "auto" && <AutoPage archs={archs} hasDocs={hasDocs} />}
              {tab === "eval" && <EvalPage archs={archs} hasDocs={hasDocs} />}
              {tab === "graph" && <GraphPage version={graphVersion} />}
            </>
          )}
        </section>
      </main>

      <footer className="px-5 pb-4 text-center text-xs text-dim">
        {health && (
          <>
            Model {health.model} · web search {health.web_search ? "on" : "off (set TAVILY_API_KEY)"}
          </>
        )}
      </footer>
    </div>
  );
}
