export type Arch = {
  id: string;
  name: string;
  color: string;
  fixes: string;
  best_for: string;
};

export type Source = {
  id: number | null;
  doc: string;
  page: number | null;
  text: string;
  score: number;
  origin: "doc" | "web" | "graph";
  url?: string;
};

export type Step = { stage: string; name: string; detail: string; at_ms: number };

export type Trace = {
  steps: Step[];
  stages_used: string[];
  llm_calls: number;
  embed_calls: number;
  web_calls: number;
  tokens_in: number;
  tokens_out: number;
  latency_ms: number;
};

export type Result = {
  arch: string;
  answer: string;
  sources: Source[];
  trace: Trace;
  error?: string;
  routed?: { arch: string; reason: string };
  [extra: string]: unknown;
};

export type Doc = { name: string; chunks: number; pages: number };
export type GraphStatus = {
  built: boolean;
  entities?: number;
  relations?: number;
  communities?: number;
  build?: { llm_calls?: number; tokens?: number };
};

export type Job<T = unknown> = {
  id: string;
  kind: string;
  status: "running" | "done" | "error";
  message: string;
  progress: number;
  result: T | null;
  error: string | null;
};

export type EvalQuestion = { id?: string; question: string; expected: string; kind: string };
export type EvalSummary = {
  arch: string;
  runs: number;
  errors: number;
  correctness: number;
  faithfulness: number;
  avg_llm_calls: number;
  avg_tokens: number;
  avg_latency_ms: number;
};
export type EvalRow = {
  qid: string;
  arch: string;
  answer?: string;
  correctness?: number;
  faithfulness?: number;
  note?: string;
  routed_to?: string | null;
  llm_calls?: number;
  tokens?: number;
  latency_ms?: number;
  error?: string;
};
export type EvalResults = { questions: EvalQuestion[]; summary: EvalSummary[]; rows: EvalRow[] };

export type GraphData = {
  status: GraphStatus;
  nodes: { id: string; name: string; type: string; degree: number; community: number }[];
  links: { source: string; target: string; relation: string }[];
};

async function req<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`/api${path}`, init);
  if (!res.ok) {
    let msg = `${res.status} ${res.statusText}`;
    try {
      const body = await res.json();
      msg = typeof body.detail === "string" ? body.detail : JSON.stringify(body.detail ?? body);
    } catch {
      /* not JSON */
    }
    throw new Error(msg);
  }
  return res.json() as Promise<T>;
}

const json = (body: unknown, method = "POST"): RequestInit => ({
  method,
  headers: { "Content-Type": "application/json" },
  body: JSON.stringify(body),
});

export const api = {
  health: () =>
    req<{ ok: boolean; model: string; key_set: boolean; web_search: boolean; chunks: number }>(
      "/health",
    ),
  architectures: () => req<Arch[]>("/architectures"),
  documents: () => req<{ documents: Doc[]; graph: GraphStatus }>("/documents"),
  upload: (files: File[]) => {
    const fd = new FormData();
    files.forEach((f) => fd.append("files", f));
    return req<{ documents: Doc[]; graph: GraphStatus; errors: string[] }>("/documents", {
      method: "POST",
      body: fd,
    });
  },
  remove: (name: string) =>
    req<{ documents: Doc[]; graph: GraphStatus }>(`/documents/${encodeURIComponent(name)}`, {
      method: "DELETE",
    }),
  buildGraph: () => req<Job>("/graph/build", { method: "POST" }),
  graph: () => req<GraphData>("/graph"),
  job: <T,>(id: string) => req<Job<T>>(`/jobs/${id}`),
  ask: (question: string, architectures: string[]) =>
    req<{ question: string; results: Result[] }>("/ask", json({ question, architectures })),
  auto: (question: string) => req<Result>("/auto", json({ question })),
  route: (question: string) =>
    req<{ arch: string; reason: string; trace: Trace }>("/route", json({ question })),
  evalState: () => req<{ questions: EvalQuestion[]; last: EvalResults | null }>("/eval"),
  saveQuestions: (questions: EvalQuestion[]) =>
    req<{ questions: EvalQuestion[] }>("/eval/questions", json({ questions }, "PUT")),
  generateQuestions: (n = 8) =>
    req<{ questions: EvalQuestion[] }>(`/eval/generate?n=${n}`, { method: "POST" }),
  runEval: (architectures: string[]) => req<Job<EvalResults>>("/eval/run", json({ architectures })),
};

export async function pollJob<T>(id: string, onTick: (j: Job<T>) => void): Promise<Job<T>> {
  for (;;) {
    const j = await api.job<T>(id);
    onTick(j);
    if (j.status !== "running") return j;
    await new Promise((r) => setTimeout(r, 1500));
  }
}
