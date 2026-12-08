import { useState } from "react";
import type { Arch, Result } from "../api";
import { Answer } from "./Answer";
import { Pipeline, STAGES } from "./Pipeline";

const fmtMs = (ms: number) => (ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms} ms`);
const stageLabel = (id: string) => STAGES.find((s) => s.id === id)?.label ?? id;

export function Metric({ label, value }: { label: string; value: string | number }) {
  return (
    <div className="rounded-lg bg-[#f7f2f3] px-2 py-1.5 text-center">
      <div className="font-display text-lg leading-none font-bold">{value}</div>
      <div className="mt-0.5 text-[11px] text-dim">{label}</div>
    </div>
  );
}

export function ResultCard({
  arch,
  result,
  loading,
  wide = false,
}: {
  arch: Arch;
  result?: Result;
  loading?: boolean;
  wide?: boolean;
}) {
  const [cited, setCited] = useState<number | null>(null);
  const [showTrace, setShowTrace] = useState(wide);
  const t = result?.trace;

  return (
    <article
      className="flex flex-col overflow-hidden rounded-2xl border border-rule bg-white shadow-sm"
      style={{ borderTop: `8px solid ${arch.color}` }}
    >
      <header className="flex items-start justify-between gap-3 px-4 pt-3">
        <div className="min-w-0">
          <h3 className="font-display text-xl leading-tight font-bold" style={{ color: arch.color }}>
            {arch.name}
          </h3>
          <p className="text-xs text-dim">Fixes: {arch.fixes}</p>
        </div>
        {typeof result?.action === "string" && <Badge color={arch.color}>retrieval {result.action}</Badge>}
        {typeof result?.mode === "string" && result.mode !== "none" && (
          <Badge color={arch.color}>{result.mode} search</Badge>
        )}
      </header>

      <div className="flex flex-1 flex-col gap-3 px-4 pt-3 pb-4">
        {loading && (
          <div className="space-y-2 py-2" aria-live="polite">
            <div className="pulse-soft h-3 w-11/12 rounded bg-[#efe8ea]" />
            <div className="pulse-soft h-3 w-9/12 rounded bg-[#efe8ea]" />
            <div className="pulse-soft h-3 w-10/12 rounded bg-[#efe8ea]" />
            <p className="text-xs text-dim">Running…</p>
          </div>
        )}

        {result?.error && (
          <p className="rounded-lg bg-red-50 p-3 text-sm text-red-800">Failed: {result.error}</p>
        )}

        {t && !result?.error && (
          <>
            <Pipeline used={t.stages_used} color={arch.color} />
            <div className="grid grid-cols-4 gap-1.5">
              <Metric label="LLM calls" value={t.llm_calls} />
              <Metric label="tokens" value={(t.tokens_in + t.tokens_out).toLocaleString()} />
              <Metric label="time" value={fmtMs(t.latency_ms)} />
              <Metric label="sources" value={result!.sources.length} />
            </div>

            <Answer text={result!.answer} color={arch.color} onCite={(n) => setCited(n === cited ? null : n)} />

            {cited !== null && result!.sources[cited - 1] && (
              <SourceBox n={cited} s={result!.sources[cited - 1]} color={arch.color} />
            )}

            <details className="text-sm" open={wide}>
              <summary className="cursor-pointer text-dim select-none hover:text-ink">
                {result!.sources.length} sources
              </summary>
              <ol className="mt-2 space-y-1.5">
                {result!.sources.map((s, i) => (
                  <li key={i}>
                    <button
                      type="button"
                      onClick={() => setCited(i + 1)}
                      className="w-full rounded-md px-2 py-1 text-left hover:bg-[#f7f2f3]"
                    >
                      <span className="font-semibold" style={{ color: arch.color }}>
                        [{i + 1}]
                      </span>{" "}
                      <span className="text-dim">{where(s)}</span>
                    </button>
                  </li>
                ))}
              </ol>
            </details>

            <div className="text-sm">
              <button
                type="button"
                onClick={() => setShowTrace((v) => !v)}
                className="text-dim hover:text-ink"
              >
                {showTrace ? "▾" : "▸"} Trace ({t.steps.length} steps)
              </button>
              {showTrace && (
                <ol className="mt-2 space-y-1 border-l-2 pl-3" style={{ borderColor: arch.color }}>
                  {t.steps.map((s, i) => (
                    <li key={i} className="text-[13px] leading-snug">
                      <span className="font-semibold">{s.name}</span>{" "}
                      <span className="text-[11px] text-dim">
                        · {stageLabel(s.stage)} · {fmtMs(s.at_ms)}
                      </span>
                      {s.detail && <div className="break-words text-dim">{s.detail}</div>}
                    </li>
                  ))}
                </ol>
              )}
            </div>
          </>
        )}
      </div>
    </article>
  );
}

function where(s: Result["sources"][number]) {
  if (s.origin === "web") return `web · ${s.doc}`;
  if (s.origin === "graph") return s.doc;
  return `${s.doc} · p.${s.page}`;
}

function SourceBox({ n, s, color }: { n: number; s: Result["sources"][number]; color: string }) {
  return (
    <div className="rounded-lg border-l-4 bg-[#faf7f8] p-3 text-[13px]" style={{ borderColor: color }}>
      <div className="mb-1 font-semibold">
        [{n}] {s.url ? (
          <a href={s.url} target="_blank" rel="noreferrer" className="underline">
            {s.doc}
          </a>
        ) : (
          where(s)
        )}
      </div>
      <p className="max-h-48 overflow-auto whitespace-pre-wrap text-dim">{s.text}</p>
    </div>
  );
}

function Badge({ color, children }: { color: string; children: React.ReactNode }) {
  return (
    <span
      className="shrink-0 rounded-full px-2 py-0.5 text-[11px] font-semibold whitespace-nowrap"
      style={{ background: `${color}1a`, color }}
    >
      {children}
    </span>
  );
}
