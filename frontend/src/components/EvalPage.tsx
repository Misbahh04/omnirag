import { useEffect, useState } from "react";
import { api, pollJob, type Arch, type EvalQuestion, type EvalResults } from "../api";

const AUTO: Arch = { id: "auto", name: "Auto (router)", color: "#8a5a00", fixes: "", best_for: "" };
const pct = (x: number) => `${Math.round(x * 100)}%`;

export function EvalPage({ archs, hasDocs }: { archs: Arch[]; hasDocs: boolean }) {
  const all = [...archs, AUTO];
  const [questions, setQuestions] = useState<EvalQuestion[]>([]);
  const [results, setResults] = useState<EvalResults | null>(null);
  const [selected, setSelected] = useState<string[]>(all.map((a) => a.id));
  const [busy, setBusy] = useState<string | null>(null);
  const [progress, setProgress] = useState(0);
  const [error, setError] = useState<string | null>(null);
  const [draft, setDraft] = useState({ question: "", expected: "" });

  useEffect(() => {
    api.evalState().then((s) => {
      setQuestions(s.questions);
      setResults(s.last);
    }, (e) => setError((e as Error).message));
  }, []);

  const archOf = (id: string) => all.find((a) => a.id === id) ?? AUTO;

  async function save(qs: EvalQuestion[]) {
    setQuestions((await api.saveQuestions(qs)).questions);
  }

  async function generate() {
    setBusy("Writing test questions from your documents…");
    setError(null);
    try {
      setQuestions((await api.generateQuestions(8)).questions);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  async function run() {
    setError(null);
    setProgress(0);
    setBusy("Running");
    try {
      const job = await api.runEval(selected);
      const done = await pollJob<EvalResults>(job.id, (j) => {
        setProgress(j.progress);
        setBusy(j.message);
      });
      if (done.status === "error") setError(done.error);
      else setResults(done.result);
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(null);
    }
  }

  const calls = questions.length * selected.length;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="font-display text-2xl font-bold">Evaluation</h2>
        <p className="text-dim">
          Run every architecture on the same questions. An LLM judge scores each answer for{" "}
          <b className="text-ink">correctness</b> (matches the expected answer) and{" "}
          <b className="text-ink">faithfulness</b> (every claim backed by its sources).
        </p>
      </div>

      <section className="rounded-2xl bg-white p-4 shadow-sm">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h3 className="font-display text-lg font-bold">Test questions ({questions.length})</h3>
          <div className="flex gap-2">
            <button
              type="button"
              onClick={generate}
              disabled={!hasDocs || !!busy}
              className="rounded-lg border border-maroon px-3 py-1.5 text-sm font-semibold text-maroon hover:bg-maroon hover:text-gold disabled:opacity-40"
            >
              Generate 8 from my documents
            </button>
            {questions.length > 0 && (
              <button
                type="button"
                onClick={() => save([])}
                disabled={!!busy}
                className="rounded-lg px-3 py-1.5 text-sm text-dim hover:text-red-700"
              >
                Clear all
              </button>
            )}
          </div>
        </div>

        <ul className="mt-3 divide-y divide-rule">
          {questions.map((q) => (
            <li key={q.id} className="flex items-start gap-3 py-2 text-sm">
              <span className="mt-0.5 shrink-0 rounded bg-[#f3eef0] px-1.5 py-0.5 text-[11px] text-dim">
                {q.kind.replace("_", " ")}
              </span>
              <div className="min-w-0 flex-1">
                <div className="font-medium">{q.question}</div>
                <div className="text-dim">Expected: {q.expected || "—"}</div>
              </div>
              <button
                type="button"
                onClick={() => save(questions.filter((x) => x.id !== q.id))}
                className="rounded px-1.5 text-dim hover:bg-red-50 hover:text-red-700"
                aria-label="Remove question"
              >
                ×
              </button>
            </li>
          ))}
        </ul>

        <form
          className="mt-3 grid gap-2 sm:grid-cols-[1fr_1fr_auto]"
          onSubmit={(e) => {
            e.preventDefault();
            if (!draft.question.trim()) return;
            save([...questions, { ...draft, kind: "custom" }]);
            setDraft({ question: "", expected: "" });
          }}
        >
          <input
            aria-label="New question"
            value={draft.question}
            onChange={(e) => setDraft({ ...draft, question: e.target.value })}
            placeholder="Add your own question"
            className="rounded-lg border border-rule px-3 py-2 text-sm outline-none focus:border-maroon"
          />
          <input
            aria-label="Expected answer"
            value={draft.expected}
            onChange={(e) => setDraft({ ...draft, expected: e.target.value })}
            placeholder="Expected answer"
            className="rounded-lg border border-rule px-3 py-2 text-sm outline-none focus:border-maroon"
          />
          <button type="submit" className="rounded-lg bg-[#f3eef0] px-3 py-2 text-sm font-semibold hover:bg-[#e9e0e3]">
            Add
          </button>
        </form>
      </section>

      <section className="rounded-2xl bg-white p-4 shadow-sm">
        <h3 className="font-display text-lg font-bold">Run</h3>
        <div className="mt-2 flex flex-wrap gap-1.5">
          {all.map((a) => {
            const on = selected.includes(a.id);
            return (
              <button
                key={a.id}
                type="button"
                aria-pressed={on}
                onClick={() => setSelected((s) => (on ? s.filter((x) => x !== a.id) : [...s, a.id]))}
                className="rounded-full border-2 px-3 py-1 text-sm font-semibold"
                style={on ? { background: a.color, borderColor: a.color, color: "#fff" } : { borderColor: a.color, color: a.color }}
              >
                {a.name}
              </button>
            );
          })}
        </div>
        <div className="mt-3 flex flex-wrap items-center gap-3">
          <button
            type="button"
            onClick={run}
            disabled={!!busy || !questions.length || !selected.length}
            className="rounded-xl bg-maroon px-5 py-2.5 font-semibold text-gold hover:bg-maroon-dark disabled:opacity-50"
          >
            Run evaluation
          </button>
          <span className="text-sm text-dim">
            {calls} runs, plus one judge call each. Expect a few minutes.
          </span>
        </div>
        {busy && (
          <div className="mt-3" aria-live="polite">
            <div className="h-2 overflow-hidden rounded-full bg-[#f3eef0]">
              <div className="h-full bg-maroon transition-all" style={{ width: `${progress * 100}%` }} />
            </div>
            <p className="mt-1 text-xs text-dim">{busy}</p>
          </div>
        )}
        {error && (
          <p className="mt-3 rounded-lg bg-red-50 p-3 text-sm text-red-800" role="alert">
            {error}
          </p>
        )}
      </section>

      {results && results.summary.length > 0 && (
        <section className="rounded-2xl bg-white p-4 shadow-sm">
          <h3 className="font-display text-lg font-bold">Results</h3>
          <div className="mt-2 overflow-x-auto">
            <table className="w-full min-w-[640px] text-sm">
              <thead>
                <tr className="border-b border-rule text-left text-dim">
                  <th className="py-2 font-medium">Architecture</th>
                  <th className="font-medium">Correctness</th>
                  <th className="font-medium">Faithfulness</th>
                  <th className="text-right font-medium">LLM calls</th>
                  <th className="text-right font-medium">Tokens</th>
                  <th className="text-right font-medium">Time</th>
                </tr>
              </thead>
              <tbody>
                {[...results.summary]
                  .sort((a, b) => b.correctness - a.correctness)
                  .map((s) => {
                    const a = archOf(s.arch);
                    return (
                      <tr key={s.arch} className="border-b border-rule last:border-0">
                        <td className="py-2 font-semibold" style={{ color: a.color }}>
                          {a.name}
                          {s.errors > 0 && <span className="ml-1 text-xs text-red-700">({s.errors} failed)</span>}
                        </td>
                        <td><Bar v={s.correctness} color={a.color} /></td>
                        <td><Bar v={s.faithfulness} color={a.color} /></td>
                        <td className="text-right tabular-nums">{s.avg_llm_calls}</td>
                        <td className="text-right tabular-nums">{s.avg_tokens.toLocaleString()}</td>
                        <td className="text-right tabular-nums">{(s.avg_latency_ms / 1000).toFixed(1)} s</td>
                      </tr>
                    );
                  })}
              </tbody>
            </table>
          </div>

          <details className="mt-4">
            <summary className="cursor-pointer text-sm text-dim hover:text-ink">Per-question answers</summary>
            <div className="mt-2 space-y-3">
              {results.questions.map((q) => (
                <div key={q.id} className="rounded-lg bg-[#faf7f8] p-3 text-sm">
                  <div className="font-semibold">{q.question}</div>
                  <div className="text-dim">Expected: {q.expected}</div>
                  <ul className="mt-2 space-y-1">
                    {results.rows
                      .filter((r) => r.qid === q.id)
                      .map((r) => (
                        <li key={r.arch}>
                          <b style={{ color: archOf(r.arch).color }}>{archOf(r.arch).name}</b>
                          {r.routed_to && <span className="text-dim"> → {archOf(r.routed_to).name}</span>}
                          {r.error ? (
                            <span className="text-red-700"> failed: {r.error}</span>
                          ) : (
                            <span className="text-dim">
                              {" "}· correct {pct(r.correctness ?? 0)} · faithful {pct(r.faithfulness ?? 0)} · {r.note}
                            </span>
                          )}
                        </li>
                      ))}
                  </ul>
                </div>
              ))}
            </div>
          </details>
        </section>
      )}
    </div>
  );
}

function Bar({ v, color }: { v: number; color: string }) {
  return (
    <div className="flex items-center gap-2 pr-4">
      <div className="h-2 w-24 overflow-hidden rounded-full bg-[#f3eef0]">
        <div className="h-full" style={{ width: pct(v), background: color }} />
      </div>
      <span className="tabular-nums">{pct(v)}</span>
    </div>
  );
}
