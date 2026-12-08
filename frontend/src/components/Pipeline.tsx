export const STAGES: { id: string; label: string; short: string }[] = [
  { id: "query", label: "Query", short: "Query" },
  { id: "retrieval", label: "Retrieve", short: "Find" },
  { id: "check_retrieval", label: "Check retrieval", short: "Grade" },
  { id: "generation", label: "Generate", short: "Write" },
  { id: "check_answer", label: "Check answer", short: "Verify" },
  { id: "loop", label: "Loop", short: "Loop" },
];

/** Which pipeline stages this architecture actually used for this question. */
export function Pipeline({ used, color }: { used: string[]; color: string }) {
  return (
    <div className="flex items-center gap-1" aria-label="Pipeline stages used">
      {STAGES.map((s, i) => {
        const on = used.includes(s.id);
        return (
          <div key={s.id} className="flex min-w-0 flex-1 items-center gap-1">
            <div
              className="min-w-0 flex-1 truncate rounded-md px-1.5 py-1 text-center text-[11px] font-medium"
              style={
                on
                  ? { background: color, color: "white" }
                  : { background: "#f1ecee", color: "#a8999e" }
              }
              title={`${s.label}: ${on ? "used" : "not used"}`}
            >
              {s.short}
            </div>
            {i < STAGES.length - 1 && <span className="text-[10px] text-rule">›</span>}
          </div>
        );
      })}
    </div>
  );
}
