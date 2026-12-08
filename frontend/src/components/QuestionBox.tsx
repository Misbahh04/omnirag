import { useState } from "react";

export const EXAMPLES = [
  "What is chunking and why does chunk size matter?",
  "How does CRAG decide when to search the web, and how is that different from Self-RAG?",
  "why do my answers make stuff up",
  "What are the main themes across these documents?",
];

export function QuestionBox({
  onAsk,
  busy,
  disabled,
  cta,
}: {
  onAsk: (q: string) => void;
  busy: boolean;
  disabled?: boolean;
  cta: string;
}) {
  const [q, setQ] = useState("");
  const submit = (text = q) => {
    const t = text.trim();
    if (t.length >= 2 && !busy && !disabled) onAsk(t);
  };
  return (
    <div>
      <form
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
        className="flex gap-2"
      >
        <label htmlFor="question" className="sr-only">
          Question
        </label>
        <input
          id="question"
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder={disabled ? "Upload a PDF first" : "Ask a question about your documents…"}
          disabled={disabled}
          className="min-w-0 flex-1 rounded-xl border border-rule bg-white px-4 py-3 text-[15px] shadow-sm outline-none focus:border-maroon disabled:bg-[#f3eef0]"
        />
        <button
          type="submit"
          disabled={busy || disabled || q.trim().length < 2}
          className="rounded-xl bg-maroon px-5 py-3 font-semibold text-gold shadow-sm hover:bg-maroon-dark disabled:opacity-50"
        >
          {busy ? "Running…" : cta}
        </button>
      </form>
      {!disabled && (
        <div className="mt-2 flex flex-wrap gap-1.5">
          {EXAMPLES.map((e) => (
            <button
              key={e}
              type="button"
              onClick={() => {
                setQ(e);
                submit(e);
              }}
              disabled={busy}
              className="rounded-full border border-rule bg-white px-3 py-1 text-xs text-dim hover:border-maroon hover:text-maroon disabled:opacity-50"
            >
              {e}
            </button>
          ))}
        </div>
      )}
    </div>
  );
}
