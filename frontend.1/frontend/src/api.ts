import { createClient } from "@supabase/supabase-js";
const env = import.meta.env;
export const base = (env.VITE_API_BASE_URL || "http://127.0.0.1:8000").replace(
  /\/+$/,
  "",
);
const key = env.VITE_SUPABASE_ANON_KEY;
function client() {
  try {
    if (env.VITE_SUPABASE_URL && key && !key.startsWith("sb_secret_"))
      return createClient(env.VITE_SUPABASE_URL, key);
  } catch {
    /* Show local configuration guidance */
  }
  return null;
}
export const auth = client();
export type Data = Record<string, any>;
export interface Task {
  id: number;
  title: string;
  problem_description: string;
  status: string;
  selected_dataset?: Data;
  created_at?: string;
  started_at?: string;
  completed_at?: string;
}
export interface EventItem {
  id: number;
  agent: string;
  action: string;
  status: string;
  message: string;
  created_at: string;
  details: Data;
}
export interface Run {
  result_id: number;
  task_id: number;
  created_at: string;
  best_model?: { name: string; metrics: Data };
  experiment_results: Data[];
  structured_report?: Data;
  data_profile?: Data;
  data_quality?: Data;
  leakage_analysis?: Data;
  target_column?: string;
  positive_label?: string;
  optimization?: Data;
  reproducibility?: Data;
}
export interface Message {
  role: "assistant" | "user";
  message: string;
}
export interface Conversation {
  result_id: number | null;
  runs: { id: number; created_at: string }[];
  messages: Message[];
}
export const isLive = (s = "") =>
  s.endsWith("_running") || ["dataset_downloading", "pending"].includes(s);
export const finished = (s = "") =>
  ["research_completed", "completed"].includes(s);
export const clean = (s: unknown) =>
  String(s ?? "")
    .replace(
      /(?:[A-Za-z]:[\\/]|\/(?:home|mnt|tmp|Users|var)\/)[^\n]*/gi,
      "[local path]",
    )
    .replace(/(?:gsk_|sb_secret_|sk-)[\w-]{8,}/gi, "[redacted]");
export const asText = (s: string) => s.replaceAll("_", " ");
export const fmt = (v: unknown) =>
  typeof v === "number" && Number.isFinite(v) ? v.toFixed(4) : "—";
export const date = (s?: string) =>
  s
    ? new Date(s).toLocaleDateString(undefined, {
        day: "numeric",
        month: "short",
        year: "numeric",
      })
    : "—";
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message);
  }
}
async function request(
  path: string,
  body?: unknown,
  signal?: AbortSignal,
  timeout = 30000,
) {
  const token = (await auth?.auth.getSession())?.data.session?.access_token;
  let res: Response;
  const control = new AbortController();
  const abort = () => control.abort();
  if (signal?.aborted) abort();
  signal?.addEventListener("abort", abort);
  const timer = timeout ? setTimeout(abort, timeout) : null;
  try {
    res = await fetch(base + path, {
      method: body === undefined ? "GET" : "POST",
      signal: control.signal,
      headers: {
        ...(token ? { Authorization: "Bearer " + token } : {}),
        ...(body === undefined ? {} : { "Content-Type": "application/json" }),
      },
      body: JSON.stringify(body),
    });
  } catch {
    throw new ApiError(
      0,
      "Cannot reach Finch. Check your connection and backend.",
    );
  } finally {
    signal?.removeEventListener("abort", abort);
    if (timer) clearTimeout(timer);
  }
  if (!res.ok) {
    const detail = (await res.json().catch(() => ({}))).detail;
    const safe =
      typeof detail === "string" &&
      /^(No saved|No relevant|No PDF|No complete|Groq rate|Check the backend|GROQ_API_KEY is missing|Research task not found|Dataset must|Currently, only|Unable to reliably)/.test(
        detail,
      );
    throw new ApiError(
      res.status,
      safe
        ? clean(detail).slice(0, 180)
        : (
            {
              401: "Sign in again.",
              403: "Access denied.",
              404: "This item is unavailable for the selected run.",
              409: "Research is already running.",
              422: "Check your input.",
              429: "Request limit reached. Try again later.",
            } as Record<number, string>
          )[res.status] ||
            "Finch could not complete this request (" + res.status + ").",
    );
  }
  return res;
}
async function json<T>(...args: Parameters<typeof request>): Promise<T> {
  const r = await request(...args);
  if (!r.headers.get("content-type")?.includes("json"))
    throw new ApiError(0, "Check the API URL in Settings.");
  return r.json();
}
const task = (id: number) => "/research-tasks/" + id;
const query = (id?: number) => (id ? "?result_id=" + id : "");
export const api = {
  health: (s: AbortSignal) =>
    json<{ status: string }>("/health", undefined, s, 8000),
  list: (s?: AbortSignal) => json<Task[]>("/research-tasks", undefined, s),
  get: (id: number, s: AbortSignal) => json<Task>(task(id), undefined, s),
  events: async (id: number, s: AbortSignal) => {
    const r = await json<{ events: EventItem[] }>(
      task(id) + "/activity",
      undefined,
      s,
    );
    return [
      ...new Map(
        r.events.map((e) => [e.id, { ...e, details: e.details || {} }]),
      ).values(),
    ].sort((a, b) => a.id - b.id);
  },
  create: (prompt: string) =>
    json<Task>("/research-tasks", {
      title:
        prompt
          .split(/[.!?\n]/)[0]
          .trim()
          .slice(0, 75) || prompt.slice(0, 60),
      problem_description: prompt,
    }),
  run: (id: number) =>
    json<Run & { status: string }>(task(id) + "/auto-run", {}, undefined, 0),
  async result(id: number, run?: number, s?: AbortSignal) {
    try {
      return await json<Run>(task(id) + "/results" + query(run), undefined, s);
    } catch (err) {
      if (err instanceof ApiError && err.status === 404) return null;
      throw err;
    }
  },
  chat: (id: number, run?: number, s?: AbortSignal) =>
    json<Conversation>(task(id) + "/chat" + query(run), undefined, s),
  ask: (id: number, result_id: number, question: string) =>
    json<{ answer: string }>(
      task(id) + "/chat",
      { question, result_id },
      undefined,
      60000,
    ),
  async download(id: number, run: number, file: string) {
    const r = await request(
      task(id) + "/exports/" + file + query(run),
      undefined,
      undefined,
      120000,
    );
    const type = r.headers.get("content-type") || "";
    if (
      !/application\/(octet-stream|pdf|x-python)|text\/(plain|x-python)/.test(
        type,
      )
    )
      throw new Error("Unexpected file type.");
    const blob = await r.blob();
    if (!blob.size) throw new Error("Empty export.");
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = file;
    document.body.append(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 30000);
  },
};
