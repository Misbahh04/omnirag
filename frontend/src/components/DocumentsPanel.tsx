import { useRef, useState } from "react";
import { api, pollJob, type Doc, type GraphStatus } from "../api";

export function DocumentsPanel({
  docs,
  graph,
  onChange,
}: {
  docs: Doc[];
  graph: GraphStatus;
  onChange: (docs: Doc[], graph: GraphStatus) => void;
}) {
  const input = useRef<HTMLInputElement>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [errors, setErrors] = useState<string[]>([]);
  const [progress, setProgress] = useState<{ msg: string; p: number } | null>(null);

  async function upload(files: FileList | null) {
    if (!files?.length) return;
    setBusy("Reading and embedding…");
    setErrors([]);
    try {
      const r = await api.upload([...files]);
      onChange(r.documents, r.graph);
      setErrors(r.errors);
    } catch (e) {
      setErrors([(e as Error).message]);
    } finally {
      setBusy(null);
      if (input.current) input.current.value = "";
    }
  }

  async function remove(name: string) {
    setBusy(`Removing ${name}…`);
    try {
      const r = await api.remove(name);
      onChange(r.documents, r.graph);
    } catch (e) {
      setErrors([(e as Error).message]);
    } finally {
      setBusy(null);
    }
  }

  async function buildGraph() {
    setErrors([]);
    try {
      const job = await api.buildGraph();
      const done = await pollJob<GraphStatus>(job.id, (j) => setProgress({ msg: j.message, p: j.progress }));
      if (done.status === "error") setErrors([done.error ?? "Graph build failed"]);
      const r = await api.documents();
      onChange(r.documents, r.graph);
    } catch (e) {
      setErrors([(e as Error).message]);
    } finally {
      setProgress(null);
    }
  }

  return (
    <aside className="flex flex-col gap-4">
      <section>
        <h2 className="font-display text-lg font-bold">Documents</h2>
        <button
          type="button"
          onClick={() => input.current?.click()}
          disabled={!!busy}
          className="mt-2 w-full rounded-xl border-2 border-dashed border-[#d9c9ce] bg-white px-3 py-4 text-sm text-dim hover:border-maroon hover:text-maroon disabled:opacity-60"
        >
          {busy ?? "+ Upload PDFs"}
        </button>
        <input
          ref={input}
          type="file"
          accept="application/pdf"
          multiple
          hidden
          onChange={(e) => upload(e.target.files)}
        />
        <ul className="mt-3 space-y-1.5">
          {docs.map((d) => (
            <li key={d.name} className="group flex items-start gap-2 rounded-lg bg-white px-3 py-2 text-sm shadow-sm">
              <div className="min-w-0 flex-1">
                <div className="truncate font-medium" title={d.name}>
                  {d.name}
                </div>
                <div className="text-xs text-dim">
                  {d.pages} pages · {d.chunks} chunks
                </div>
              </div>
              <button
                type="button"
                onClick={() => remove(d.name)}
                className="rounded px-1.5 text-dim hover:bg-red-50 hover:text-red-700"
                aria-label={`Remove ${d.name}`}
                title="Remove"
              >
                ×
              </button>
            </li>
          ))}
          {!docs.length && <li className="text-sm text-dim">No documents yet.</li>}
        </ul>
      </section>

      <section className="rounded-xl bg-white p-3 shadow-sm">
        <h3 className="font-display font-bold" style={{ color: "#00838f" }}>
          Knowledge graph
        </h3>
        <p className="mt-0.5 text-xs text-dim">
          GraphRAG needs it. An LLM reads every chunk once, so it takes a while.
        </p>
        {graph.built ? (
          <p className="mt-2 text-sm">
            {graph.entities} entities · {graph.relations} relations · {graph.communities} communities
            {graph.build?.llm_calls ? (
              <span className="block text-xs text-dim">
                built with {graph.build.llm_calls} LLM calls
              </span>
            ) : null}
          </p>
        ) : (
          <p className="mt-2 text-sm text-dim">Not built yet.</p>
        )}
        {progress ? (
          <div className="mt-2" aria-live="polite">
            <div className="h-2 overflow-hidden rounded-full bg-[#e0f2f1]">
              <div className="h-full bg-[#00838f] transition-all" style={{ width: `${progress.p * 100}%` }} />
            </div>
            <p className="mt-1 text-xs text-dim">{progress.msg}</p>
          </div>
        ) : (
          <button
            type="button"
            onClick={buildGraph}
            disabled={!docs.length}
            className="mt-2 w-full rounded-lg bg-[#00838f] px-3 py-1.5 text-sm font-semibold text-white hover:opacity-90 disabled:opacity-40"
          >
            {graph.built ? "Rebuild graph" : "Build graph"}
          </button>
        )}
      </section>

      {errors.length > 0 && (
        <ul className="space-y-1 rounded-lg bg-red-50 p-3 text-sm text-red-800" role="alert">
          {errors.map((e, i) => (
            <li key={i}>{e}</li>
          ))}
        </ul>
      )}
    </aside>
  );
}
