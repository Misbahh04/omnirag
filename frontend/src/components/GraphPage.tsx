import { useEffect, useMemo, useState } from "react";
import { api, type GraphData } from "../api";

const PALETTE = ["#00838f", "#c2185b", "#2f5bea", "#e8710a", "#2e8b57", "#d32f2f", "#8a5a00", "#5b6475"];
const W = 900;
const H = 600;

type P = { x: number; y: number; vx: number; vy: number };

/** Small force-directed layout, run once on load (no extra library). */
function layout(data: GraphData): Record<string, P> {
  const pos: Record<string, P> = {};
  data.nodes.forEach((n, i) => {
    const a = (i / data.nodes.length) * Math.PI * 2 + n.community;
    pos[n.id] = { x: W / 2 + Math.cos(a) * 220, y: H / 2 + Math.sin(a) * 180, vx: 0, vy: 0 };
  });
  const nodes = data.nodes.map((n) => pos[n.id]);
  for (let it = 0; it < 260; it++) {
    const cool = 1 - it / 260;
    for (let i = 0; i < nodes.length; i++)
      for (let j = i + 1; j < nodes.length; j++) {
        const a = nodes[i], b = nodes[j];
        let dx = a.x - b.x, dy = a.y - b.y;
        const d2 = Math.max(dx * dx + dy * dy, 25);
        const f = 1800 / d2;
        const d = Math.sqrt(d2);
        dx /= d; dy /= d;
        a.vx += dx * f; a.vy += dy * f; b.vx -= dx * f; b.vy -= dy * f;
      }
    for (const l of data.links) {
      const a = pos[l.source], b = pos[l.target];
      if (!a || !b) continue;
      const dx = b.x - a.x, dy = b.y - a.y;
      const d = Math.sqrt(dx * dx + dy * dy) || 1;
      const f = (d - 70) * 0.02;
      a.vx += (dx / d) * f; a.vy += (dy / d) * f; b.vx -= (dx / d) * f; b.vy -= (dy / d) * f;
    }
    for (const p of nodes) {
      p.vx += (W / 2 - p.x) * 0.004; p.vy += (H / 2 - p.y) * 0.004;
      p.x = Math.min(W - 20, Math.max(20, p.x + p.vx * cool));
      p.y = Math.min(H - 20, Math.max(20, p.y + p.vy * cool));
      p.vx *= 0.5; p.vy *= 0.5;
    }
  }
  return pos;
}

export function GraphPage({ version }: { version: number }) {
  const [data, setData] = useState<GraphData | null>(null);
  const [hover, setHover] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    api.graph().then(setData, (e) => setError((e as Error).message));
  }, [version]);

  const pos = useMemo(() => (data ? layout(data) : {}), [data]);
  const linked = useMemo(() => {
    const s = new Set<string>();
    if (hover && data)
      for (const l of data.links) {
        if (l.source === hover) s.add(l.target);
        if (l.target === hover) s.add(l.source);
      }
    return s;
  }, [hover, data]);

  if (error) return <p className="text-red-700">{error}</p>;
  if (!data) return <p className="text-dim">Loading…</p>;
  if (!data.status.built)
    return (
      <p className="rounded-xl bg-white p-6 text-dim shadow-sm">
        No knowledge graph yet. Click <b className="text-ink">Build graph</b> in the Documents panel.
      </p>
    );

  const maxDeg = Math.max(...data.nodes.map((n) => n.degree), 1);
  const hovered = data.nodes.find((n) => n.id === hover);

  return (
    <div className="space-y-3">
      <div>
        <h2 className="font-display text-2xl font-bold" style={{ color: "#00838f" }}>
          Knowledge graph
        </h2>
        <p className="text-dim">
          The {data.nodes.length} most-connected of {data.status.entities} entities, coloured by
          community. Hover a node to see its connections.
        </p>
      </div>
      <div className="relative overflow-hidden rounded-2xl bg-white shadow-sm">
        <svg viewBox={`0 0 ${W} ${H}`} className="h-auto w-full" role="img" aria-label="Entity graph">
          {data.links.map((l, i) => {
            const a = pos[l.source], b = pos[l.target];
            if (!a || !b) return null;
            const on = hover && (l.source === hover || l.target === hover);
            return (
              <line key={i} x1={a.x} y1={a.y} x2={b.x} y2={b.y}
                stroke={on ? "#1d1418" : "#d9cfd2"} strokeWidth={on ? 1.6 : 0.8}
                opacity={hover && !on ? 0.25 : 1} />
            );
          })}
          {data.nodes.map((n) => {
            const p = pos[n.id];
            const r = 4 + (n.degree / maxDeg) * 10;
            const dim = hover && n.id !== hover && !linked.has(n.id);
            const color = n.community < 0 ? "#a8999e" : PALETTE[n.community % PALETTE.length];
            return (
              <g key={n.id} onMouseEnter={() => setHover(n.id)} onMouseLeave={() => setHover(null)}
                opacity={dim ? 0.2 : 1} className="cursor-pointer">
                <circle cx={p.x} cy={p.y} r={r} fill={color} stroke="white" strokeWidth={1.5} />
                {(n.degree / maxDeg > 0.35 || n.id === hover || linked.has(n.id)) && (
                  <text x={p.x + r + 3} y={p.y + 4} fontSize={12} fill="#1d1418"
                    stroke="white" strokeWidth={3} paintOrder="stroke">
                    {n.name}
                  </text>
                )}
              </g>
            );
          })}
        </svg>
        {hovered && (
          <div className="pointer-events-none absolute top-3 left-3 max-w-xs rounded-lg bg-white/95 p-3 text-sm shadow">
            <div className="font-semibold">{hovered.name}</div>
            <div className="text-xs text-dim">{hovered.type} · {hovered.degree} connections</div>
            <ul className="mt-1 text-xs text-dim">
              {data.links
                .filter((l) => l.source === hover || l.target === hover)
                .slice(0, 6)
                .map((l, i) => {
                  const other = data.nodes.find((n) => n.id === (l.source === hover ? l.target : l.source));
                  return <li key={i}>{l.relation} → {other?.name}</li>;
                })}
            </ul>
          </div>
        )}
      </div>
    </div>
  );
}
