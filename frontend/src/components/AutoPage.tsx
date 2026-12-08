import { useState } from "react";
import { api, type Arch, type Result } from "../api";
import { QuestionBox } from "./QuestionBox";
import { ResultCard } from "./ResultCard";

export function AutoPage({ archs, hasDocs }: { archs: Arch[]; hasDocs: boolean }) {
  const [busy, setBusy] = useState(false);
  const [routed, setRouted] = useState<{ arch: string; reason: string; trace: Result["trace"] } | null>(null);
  const [result, setResult] = useState<Result | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function ask(q: string) {
    setBusy(true);
    setRouted(null);
    setResult(null);
    setError(null);
    try {
      // Two steps so the router's pick shows up before the (slower) answer.
      const r = await api.route(q);
      setRouted(r);
      const res = (await api.ask(q, [r.arch])).results[0];
      if (res.error) throw new Error(res.error);
      // Fold the router's call into the totals so the cost shown is honest.
      const t = res.trace;
      const offset = r.trace.latency_ms;
      setResult({
        ...res,
        trace: {
          ...t,
          llm_calls: t.llm_calls + r.trace.llm_calls,
          tokens_in: t.tokens_in + r.trace.tokens_in,
          tokens_out: t.tokens_out + r.trace.tokens_out,
          latency_ms: t.latency_ms + offset,
          stages_used: t.stages_used.includes("query") ? t.stages_used : ["query", ...t.stages_used],
          steps: [...r.trace.steps, ...t.steps.map((s) => ({ ...s, at_ms: s.at_ms + offset }))],
        },
      });
    } catch (e) {
      setError((e as Error).message);
    } finally {
      setBusy(false);
    }
  }

  const arch = routed ? archs.find((a) => a.id === routed.arch) : undefined;

  return (
    <div className="mx-auto max-w-3xl space-y-4">
      <div>
        <h2 className="font-display text-2xl font-bold">The Multiplex</h2>
        <p className="text-dim">
          One quick LLM call reads your question and picks the architecture that suits it, then runs
          only that one.
        </p>
      </div>
      <QuestionBox onAsk={ask} busy={busy} disabled={!hasDocs} cta="Ask" />

      {busy && !routed && <p className="pulse-soft text-dim">Choosing an architecture…</p>}
      {error && (
        <p className="rounded-lg bg-red-50 p-3 text-sm text-red-800" role="alert">
          {error}
        </p>
      )}

      {routed && arch && (
        <>
          <div
            className="rounded-2xl p-4 text-white shadow-sm"
            style={{ background: `linear-gradient(120deg, #5c0b1c, ${arch.color})` }}
          >
            <div className="text-sm opacity-80">Router picked</div>
            <div className="font-display text-3xl font-extrabold text-gold">{arch.name}</div>
            <p className="mt-1">{routed.reason}</p>
          </div>
          <ResultCard arch={arch} result={result ?? undefined} loading={!result && busy} wide />
        </>
      )}
    </div>
  );
}
