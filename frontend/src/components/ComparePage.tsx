import { useState } from "react";
import { api, type Arch, type Result } from "../api";
import { QuestionBox } from "./QuestionBox";
import { ResultCard } from "./ResultCard";

export function ComparePage({ archs, hasDocs }: { archs: Arch[]; hasDocs: boolean }) {
  const [selected, setSelected] = useState<string[]>(archs.map((a) => a.id));
  const [results, setResults] = useState<Record<string, Result>>({});
  const [pending, setPending] = useState<string[]>([]);
  const [question, setQuestion] = useState("");

  async function ask(q: string) {
    setQuestion(q);
    setResults({});
    const run = archs.filter((a) => selected.includes(a.id)).map((a) => a.id);
    setPending(run);
    // One request per architecture so each card fills in as soon as it finishes.
    await Promise.all(
      run.map(async (id) => {
        try {
          const r = await api.ask(q, [id]);
          setResults((prev) => ({ ...prev, [id]: r.results[0] }));
        } catch (e) {
          setResults((prev) => ({
            ...prev,
            [id]: { arch: id, error: (e as Error).message } as Result,
          }));
        } finally {
          setPending((p) => p.filter((x) => x !== id));
        }
      }),
    );
  }

  const shown = archs.filter((a) => results[a.id] || pending.includes(a.id));
  const done = Object.values(results).filter((r) => !r.error);
  const fastest = done.length ? done.reduce((a, b) => (a.trace.latency_ms < b.trace.latency_ms ? a : b)) : null;
  const cheapest = done.length
    ? done.reduce((a, b) =>
        a.trace.tokens_in + a.trace.tokens_out < b.trace.tokens_in + b.trace.tokens_out ? a : b,
      )
    : null;
  const nameOf = (id: string) => archs.find((a) => a.id === id)?.name ?? id;

  return (
    <div className="space-y-4">
      <QuestionBox onAsk={ask} busy={pending.length > 0} disabled={!hasDocs} cta="Compare" />

      <fieldset className="flex flex-wrap gap-1.5">
        <legend className="sr-only">Architectures to run</legend>
        {archs.map((a) => {
          const on = selected.includes(a.id);
          return (
            <button
              key={a.id}
              type="button"
              aria-pressed={on}
              onClick={() => setSelected((s) => (on ? s.filter((x) => x !== a.id) : [...s, a.id]))}
              className="rounded-full border-2 px-3 py-1 text-sm font-semibold transition"
              style={
                on
                  ? { background: a.color, borderColor: a.color, color: "white" }
                  : { borderColor: a.color, color: a.color, background: "white" }
              }
              title={a.best_for}
            >
              {a.name}
            </button>
          );
        })}
      </fieldset>

      {question && (
        <div className="flex flex-wrap items-baseline justify-between gap-2">
          <p className="font-display text-xl font-bold">“{question}”</p>
          {pending.length === 0 && fastest && cheapest && (
            <p className="text-sm text-dim">
              Fastest: <b className="text-ink">{nameOf(fastest.arch)}</b> · fewest tokens:{" "}
              <b className="text-ink">{nameOf(cheapest.arch)}</b>
            </p>
          )}
        </div>
      )}

      <div className="grid gap-4 md:grid-cols-2 2xl:grid-cols-3">
        {shown.map((a) => (
          <ResultCard key={a.id} arch={a} result={results[a.id]} loading={!results[a.id]} />
        ))}
      </div>

      {!question && <Intro archs={archs} />}
    </div>
  );
}

function Intro({ archs }: { archs: Arch[] }) {
  return (
    <div className="grid gap-3 sm:grid-cols-2 lg:grid-cols-4">
      {archs.map((a, i) => (
        <div key={a.id} className="rounded-xl bg-white p-3 shadow-sm" style={{ borderTop: `6px solid ${a.color}` }}>
          <div className="text-xs text-dim">Film {i + 1}</div>
          <div className="font-display text-lg leading-tight font-bold">{a.name}</div>
          <div className="mt-1 text-sm">{a.fixes}</div>
          <div className="mt-1 text-xs text-dim">Best for: {a.best_for}</div>
        </div>
      ))}
    </div>
  );
}
