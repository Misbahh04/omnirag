import type { ReactNode } from "react";

/** Renders the model's light markdown (bold, bullets) and turns [n] into citation buttons. */
export function Answer({
  text,
  color,
  onCite,
}: {
  text: string;
  color: string;
  onCite?: (n: number) => void;
}) {
  const blocks: ReactNode[] = [];
  let bullets: ReactNode[] = [];
  const flush = () => {
    if (bullets.length) blocks.push(<ul key={`u${blocks.length}`}>{bullets}</ul>);
    bullets = [];
  };
  text.split("\n").forEach((raw, i) => {
    const line = raw.trim();
    if (!line) return flush();
    const m = line.match(/^([*\-•]|\d+\.)\s+(.*)$/);
    if (m) {
      bullets.push(<li key={i}>{inline(m[2], color, onCite)}</li>);
    } else {
      flush();
      blocks.push(<p key={i}>{inline(line.replace(/^#+\s*/, ""), color, onCite)}</p>);
    }
  });
  flush();
  return <div className="answer text-[15px] leading-relaxed">{blocks}</div>;
}

function inline(s: string, color: string, onCite?: (n: number) => void): ReactNode[] {
  const out: ReactNode[] = [];
  // [3] and the model's other habit, [1, 4]
  const re = /\*\*(.+?)\*\*|\[(\d+(?:\s*,\s*\d+)*)\]/g;
  let last = 0;
  let m: RegExpExecArray | null;
  while ((m = re.exec(s))) {
    if (m.index > last) out.push(s.slice(last, m.index));
    if (m[1]) out.push(<strong key={m.index}>{inline(m[1], color, onCite)}</strong>);
    else {
      for (const n of m[2].split(",").map((x) => Number(x.trim())))
      out.push(
        <button
          key={`${m.index}-${n}`}
          type="button"
          onClick={() => onCite?.(n)}
          className="mx-px inline-flex h-[18px] min-w-[18px] items-center justify-center rounded-full px-1 align-[2px] text-[11px] font-semibold text-white hover:opacity-80"
          style={{ background: color }}
          title={`Show source ${n}`}
        >
          {n}
        </button>,
      );
    }
    last = m.index + m[0].length;
  }
  if (last < s.length) out.push(s.slice(last));
  return out;
}
