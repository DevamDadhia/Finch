import { useState, useRef, useEffect } from "react";
import { useSearchParams } from "react-router-dom";
import { motion } from "framer-motion";
import {
  Check,
  ArrowUp,
  ChevronRight,
  Expand,
  Shrink,
  Radio,
  Activity,
  AlertTriangle,
  Copy,
  LoaderCircle,
} from "lucide-react";
import Markdown from "react-markdown";
import gfm from "remark-gfm";
import {
  api,
  ApiError,
  type Task,
  type EventItem,
  type Run,
  type Conversation,
  type Message,
  asText,
  date,
  clean,
  finished,
  isLive,
} from "./api";
import { Bird } from "./Login";
import { Empty, Export } from "./shared";
import Stage from "./Stage";

const names = ["Discovery", "Analysis", "Experiments", "Evaluation", "Results"];
const checkpoints = [
  "dataset_selected",
  "eda_completed",
  "best_model_selected",
  "experimentation_completed",
  "research_completed",
];
const failure: Record<string, string> = {
  analysis_failed: "Analysis failed. Check the target and dataset quality.",
  experimentation_failed: "Model training or evaluation failed.",
  reporting_failed: "The reporting step failed.",
  research_failed: "Research stopped. See the last recorded event below.",
};

function useResearch(
  id: number,
  task: Task | undefined,
  update: (t: Task) => void,
  pending: boolean,
  outcome?: { message: string; time: number },
) {
  const [events, setEvents] = useState<EventItem[]>([]),
    [error, warn] = useState(""),
    [refresh, retry] = useState(0),
    [loading, load] = useState(true);
  const [result, setResult] = useState<Run | null>(null),
    [chat, setChat] = useState<Conversation>(),
    [chosen, select] = useState<number>();
  const [historyError, historyWarn] = useState(""),
    [historyLoading, wait] = useState(false);
  useEffect(() => {
    let stopped = false,
      timer: number,
      errors = 0,
      start = Date.now(),
      finalChecks = 0;
    const c = new AbortController();
    async function tick() {
      let delay = 2000;
      try {
        const t = await api.get(id, c.signal);
        if (stopped) return;
        update(t);
        const list = await api.events(id, c.signal);
        if (stopped) return;
        setEvents(list);
        warn("");
        errors = 0;
        const tail = list.at(-1);
        if (finished(t.status) || t.status === "failed") {
          if (
            ["research_failed", "research_completed"].includes(
              tail?.action || "",
            ) ||
            finalChecks++ >= 2
          )
            return;
        } else if (
          t.status === "pending" &&
          Date.now() - start > 60000 &&
          !pending
        ) {
          warn("This task is pending. Refresh to check again.");
          return;
        } else if (!isLive(t.status) && t.status !== "dataset_downloaded")
          return;
        else if (
          t.status === "dataset_downloaded" &&
          !pending &&
          Date.now() - start > 15000
        )
          return;
        if (Date.now() - start > 4 * 3600000) {
          warn("Monitoring paused after four hours. Refresh to resume.");
          return;
        }
      } catch (e) {
        if (stopped) return;
        warn((e as Error).message);
        if (++errors >= 5 || (e instanceof ApiError && e.status === 404))
          return;
        delay = Math.min(16000, 2000 * 2 ** errors);
      } finally {
        if (!stopped) load(false);
      }
      if (!stopped) timer = window.setTimeout(tick, delay);
    }
    tick();
    return () => {
      stopped = true;
      clearTimeout(timer);
      c.abort();
    };
  }, [id, refresh, outcome?.time]);
  const terminal = task && (finished(task.status) || task.status === "failed");
  useEffect(() => {
    if (!terminal) return;
    const c = new AbortController();
    wait(true);
    historyWarn("");
    setResult(null);
    Promise.allSettled([
      api.result(id, chosen, c.signal),
      api.chat(id, chosen, c.signal),
    ]).then(([r, h]) => {
      if (c.signal.aborted) return;
      const res = r.status === "fulfilled" ? r.value : null;
      const messages = h.status === "fulfilled" ? h.value : undefined;
      setResult(res);
      setChat(messages?.result_id === res?.result_id ? messages : undefined);
      if (r.status === "rejected") historyWarn(r.reason.message);
      else if (h.status === "rejected")
        historyWarn("Could not load the conversation. Refresh to retry.");
      else if (res && messages?.result_id !== res.result_id)
        historyWarn("The saved run changed. Refresh to sync.");
      wait(false);
    });
    return () => c.abort();
  }, [terminal, task?.completed_at, id, chosen, refresh]);
  return {
    events,
    error,
    loading,
    refresh: () => retry((v) => v + 1),
    result,
    chat,
    select,
    historyError,
    historyLoading,
  };
}
type Props = {
  id: number;
  task?: Task;
  update: (t: Task) => void;
  pending: boolean;
  outcome?: { message: string; time: number };
  go: (s: string) => void;
};
export default function Workspace({
  id,
  task,
  update,
  pending,
  outcome,
  go,
}: Props) {
  const {
    events,
    error,
    loading,
    refresh,
    result,
    chat,
    select,
    historyError,
    historyLoading,
  } = useResearch(id, task, update, pending, outcome);
  const [params, setParams] = useSearchParams();
  const [width, resize] = useState(35),
    [full, expand] = useState(false),
    [mobile, toggle] = useState(false);
  const container = useRef<HTMLDivElement>(null);
  if (!task)
    return (
      <Empty>
        {loading ? "Loading workspace…" : error || "Task unavailable."}{" "}
        <button className="btn" onClick={refresh}>
          Refresh
        </button>
      </Empty>
    );
  const historical = !!(
    result &&
    chat?.runs.length &&
    result.result_id !== chat.runs[0].id
  );
  const previous = historical || (task.status === "failed" && !!result);
  const start = events.findLastIndex((e) => e.action === "research_started");
  const current = previous ? [] : events.slice(Math.max(0, start));
  const last = current.at(-1),
    done = finished(task.status) || previous;
  const failed = !previous && task.status === "failed";
  const live = !done && !failed;
  const stage = done
    ? 4
    : current.some(
          (e) =>
            [
              "evaluation_plots_started",
              "best_model_selected",
              "experimentation_completed",
            ].includes(e.action) || e.agent === "research_reporting",
        ) || task.status === "research_reporting_running"
      ? 3
      : task.status === "ml_experimentation_running" ||
          current.some((e) => e.agent === "ml_experimentation")
        ? 2
        : [
              "research_running",
              "data_analysis_running",
              "dataset_downloaded",
            ].includes(task.status) ||
            current.some((e) => e.agent === "data_analyst")
          ? 1
          : 0;
  const chosen = params.get("stage");
  const tab = chosen && /^[0-4]$/.test(chosen) ? Number(chosen) : stage;
  function pick(i: number) {
    toggle(false);
    setParams({ stage: String(i) }, { replace: true });
  }
  const failureMessage = current.findLast(
    (e) => failure[e.action] && e.action !== "research_failed",
  );
  const problem = error || historyError || (!done && outcome?.message) || "";
  const time = last?.details.duration_seconds;
  const run = done ? result : null;
  return (
    <main
      className={"work " + (full ? "full " : "") + (mobile ? "talk" : "")}
      ref={container}
    >
      <div className="mobileSwitch">
        <button
          onClick={() => toggle(true)}
          className={mobile ? "selected" : ""}
        >
          Conversation
        </button>
        <button
          className={!mobile ? "selected" : ""}
          onClick={() => toggle(false)}
        >
          Research canvas
        </button>
      </div>
      <div
        className="workBody"
        style={{
          gridTemplateColumns: full ? "1fr" : width + "% 12px minmax(0,1fr)",
        }}
      >
        <motion.section layoutId="composer" className="copilot">
          <div className="panelHead">
            <Bird size={29} />
            <b>Finch copilot</b>
            <div className="grow" />
            <button className="link" onClick={() => go("/")}>
              New research
            </button>
          </div>
          <Chat
            key={run?.result_id ?? "live"}
            task={task}
            run={run}
            chat={chat}
            events={current}
            pick={pick}
            failed={failed}
          />
        </motion.section>
        <div
          className="resize"
          role="separator"
          aria-label="Conversation width"
          aria-orientation="vertical"
          aria-valuenow={width}
          aria-valuemin={26}
          aria-valuemax={50}
          tabIndex={0}
          onKeyDown={(e) => {
            if (e.key === "ArrowRight" || e.key === "ArrowLeft")
              resize(
                Math.min(
                  50,
                  Math.max(26, width + (e.key === "ArrowRight" ? 2 : -2)),
                ),
              );
          }}
          onPointerDown={(e) => e.currentTarget.setPointerCapture(e.pointerId)}
          onPointerMove={(e) => {
            if (!e.currentTarget.hasPointerCapture(e.pointerId)) return;
            const rect = container.current!.getBoundingClientRect();
            resize(
              Math.max(
                26,
                Math.min(50, ((e.clientX - rect.left) / rect.width) * 100),
              ),
            );
          }}
        />
        <motion.section
          initial={{ opacity: 0, x: 12 }}
          animate={{ opacity: 1, x: 0 }}
          className="canvas"
        >
          <div className="workHeader">
            <div className="spread">
              <span className="eyebrow">Research canvas · #{id}</span>
              <div className="row">
                {chat?.runs.length ? (
                  <select
                    aria-label="Select saved run"
                    value={run?.result_id || ""}
                    onChange={(e) => select(Number(e.target.value))}
                  >
                    {chat.runs.map((r) => (
                      <option key={r.id} value={r.id}>
                        Run #{r.id} · {date(r.created_at)}
                      </option>
                    ))}
                  </select>
                ) : null}
                <button
                  className="icon expand"
                  onClick={() => expand(!full)}
                  aria-label={full ? "Show conversation" : "Expand canvas"}
                >
                  {full ? <Shrink /> : <Expand />}
                </button>
              </div>
            </div>
            <h2>{task.title}</h2>
            <div className="tracker">
              {names.map((n, i) => (
                <button
                  key={n}
                  onClick={() => pick(i)}
                  aria-pressed={tab === i}
                  className={
                    (i < stage || done
                      ? "pass "
                      : i === stage
                        ? failed
                          ? "fail "
                          : "now "
                        : "") + (tab === i ? "selected" : "")
                  }
                >
                  <span>
                    {i < stage || done ? (
                      <Check />
                    ) : i === stage && failed ? (
                      "!"
                    ) : (
                      "0" + (i + 1)
                    )}
                  </span>
                  {n}
                </button>
              ))}
            </div>
          </div>
          <div className="scrollpane" key={tab + ":" + run?.result_id}>
            {problem && (
              <div className="warning">
                {problem} <button onClick={refresh}>Refresh</button>
              </div>
            )}
            {previous && (
              <div className="note">
                Viewing an earlier saved result. The activity feed and dataset
                selection are task-wide and hidden here.
              </div>
            )}
            {failed && (
              <div className="warning">
                {failureMessage
                  ? failure[failureMessage.action]
                  : "Research stopped. Check the timeline for the last recorded step."}
              </div>
            )}
            {live && (
              <div className="livebar">
                <Radio />{" "}
                <span>{clean(last?.message || asText(task.status))}</span>
                {chosen && (
                  <button
                    className="link"
                    onClick={() => setParams({}, { replace: true })}
                  >
                    Return to live
                  </button>
                )}
              </div>
            )}
            {done && historyLoading ? (
              <Empty>Loading saved results…</Empty>
            ) : (
              <Stage
                key={tab}
                tab={tab}
                task={task}
                run={run}
                events={current}
                previous={previous}
                duration={time}
                pick={pick}
              />
            )}
          </div>
          {!previous && <Timeline events={current} />}
        </motion.section>
      </div>
    </main>
  );
}

function MarkdownReply({ text }: { text: string }) {
  return (
    <div className="markdown">
      <Markdown
        remarkPlugins={[gfm]}
        skipHtml
        components={{
          img: () => null,
          a: ({ children }) => <span>{children}</span>,
          pre: ({ children }) => (
            <pre>
              <button
                title="Copy code"
                onClick={(e) =>
                  navigator.clipboard.writeText(
                    e.currentTarget.parentElement?.textContent || "",
                  )
                }
              >
                <Copy />
              </button>
              {children}
            </pre>
          ),
        }}
      >
        {text}
      </Markdown>
    </div>
  );
}

function Chat({
  task,
  events,
  run,
  chat,
  pick,
  failed,
}: {
  task: Task;
  events: EventItem[];
  run: Run | null;
  chat?: Conversation;
  pick: (i: number) => void;
  failed: boolean;
}) {
  const [extra, append] = useState<Message[]>([]),
    [q, set] = useState(""),
    [busy, wait] = useState(false),
    [error, warn] = useState("");
  const ref = useRef<HTMLDivElement>(null);
  const messages = [...(chat?.messages || []), ...extra];
  const milestones = events.filter((e) => checkpoints.includes(e.action));
  const ready = !!run && !!chat;
  useEffect(() => {
    const el = ref.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [messages.length, busy]);
  async function ask() {
    const question = q.trim();
    if (!question || !run || !ready || busy) return;
    wait(true);
    warn("");
    try {
      const r = await api.ask(task.id, run.result_id, question);
      append((a) => [
        ...a,
        { role: "user", message: question },
        { role: "assistant", message: r.answer },
      ]);
      set("");
    } catch (e) {
      warn((e as Error).message);
    } finally {
      wait(false);
    }
  }
  return (
    <>
      <div className="chatlog stack" ref={ref}>
        <div className="bubble">{task.problem_description}</div>
        <div className="row">
          <Bird size={24} />
          <b>Finch</b>
        </div>
        {milestones.length ? (
          <div className="milestones">
            {milestones.map((e) => (
              <button
                key={e.id}
                onClick={() => pick(checkpoints.indexOf(e.action))}
              >
                <Check />
                <span>{clean(e.message)}</span>
                <ChevronRight />
              </button>
            ))}
          </div>
        ) : (
          <p>
            {run
              ? "Explore your saved results."
              : failed
                ? "Research stopped."
                : finished(task.status)
                  ? "Checking saved results…"
                  : "Coordinating dataset discovery, analysis and experiments."}
          </p>
        )}
        {run && (
          <>
            <p>
              Selected model: <strong>{run.best_model?.name}</strong>. Test F1:{" "}
              <strong>
                {run.best_model?.metrics?.test_f1_score ?? "unavailable"}
              </strong>
              .
            </p>
            <div className="row flex-wrap">
              <button className="chip" onClick={() => pick(3)}>
                Compare models
              </button>
              <button className="chip" onClick={() => pick(1)}>
                Data quality
              </button>
              <button className="chip" onClick={() => pick(2)}>
                Optimization
              </button>
              <button className="chip" onClick={() => pick(4)}>
                Downloads
              </button>
            </div>
          </>
        )}
        {messages.map((m, i) =>
          m.role === "user" ? (
            <div key={i} className="bubble">
              {m.message}
            </div>
          ) : (
            <div key={i}>
              <div className="row">
                <Bird size={22} />
                <b>Finch</b>
              </div>
              <MarkdownReply text={m.message} />
              <div className="row flex-wrap">
                {/class|quality|missing|leak/i.test(m.message) && (
                  <button className="chip" onClick={() => pick(1)}>
                    Dataset checks
                  </button>
                )}
                <button className="chip" onClick={() => pick(3)}>
                  Evaluation
                </button>
                {run && (
                  <Export
                    run={run}
                    index={/download.*model|joblib/i.test(m.message) ? 1 : 2}
                  />
                )}
              </div>
            </div>
          ),
        )}
        {busy && (
          <p className="row">
            <LoaderCircle className="spin" />
            Consulting the saved results…
          </p>
        )}
      </div>
      <div className="askArea">
        {error && (
          <div role="alert" className="warning">
            {error}
          </div>
        )}
        {ready && !messages.length && !q && (
          <button
            className="link"
            onClick={() =>
              set(
                "Why did this model win? Compare the actual CV and test scores.",
              )
            }
          >
            Why did this model win?
          </button>
        )}
        <form
          className="ask"
          onSubmit={(e) => {
            e.preventDefault();
            ask();
          }}
        >
          <textarea
            rows={2}
            disabled={!ready || busy}
            placeholder={
              ready ? "Ask about this run…" : "Chat requires a saved result"
            }
            aria-label="Research question"
            value={q}
            maxLength={2000}
            onChange={(e) => set(e.target.value)}
            onKeyDown={(e) => {
              if (
                e.key === "Enter" &&
                !e.shiftKey &&
                !e.nativeEvent.isComposing
              ) {
                e.preventDefault();
                ask();
              }
            }}
          />
          <button
            className="send"
            disabled={!q.trim() || !ready || busy}
            aria-label="Ask Finch"
          >
            <ArrowUp />
          </button>
        </form>
        <small>
          {ready
            ? "Questions, recent messages and results go to Groq."
            : "Questions unlock after a result is saved."}
        </small>
      </div>
    </>
  );
}

function Timeline({ events }: { events: EventItem[] }) {
  const [filter, set] = useState("all"),
    [follow, check] = useState(true),
    ref = useRef<HTMLDivElement>(null);
  const atEnd = useRef(true);
  useEffect(() => {
    const el = ref.current;
    if (el && follow && atEnd.current) el.scrollTop = el.scrollHeight;
  }, [events.length, follow]);
  const filtered = events.filter(
    (e) => filter === "all" || e.status === filter || filter === e.agent,
  );
  const groups: EventItem[][] = [];
  for (const e of filtered) {
    const last = groups.at(-1);
    if (
      e.action === "optimization_trial" &&
      last?.[0].action === e.action &&
      last[0].details.model === e.details.model
    )
      last.push(e);
    else groups.push([e]);
  }
  function item(e: EventItem) {
    const details = JSON.stringify(
      e.details,
      (k, v) =>
        /path|reasoning|token|secret|traceback|password|api_key|credential/i.test(
          k,
        )
          ? undefined
          : typeof v === "string"
            ? clean(v)
            : v,
      2,
    );
    return (
      <details key={e.id}>
        <summary>
          <time>{new Date(e.created_at).toLocaleTimeString()}</time>{" "}
          {["warning", "failed"].includes(e.status) && <AlertTriangle />}
          <b>{asText(e.agent)}</b> · {clean(e.message)}
        </summary>
        <small>
          {asText(e.action)} · {e.status}
        </small>
        {details !== "{}" && <pre>{details}</pre>}
      </details>
    );
  }
  return (
    <details
      className="timeline"
      onToggle={(e) => {
        if (e.currentTarget.open && follow && ref.current)
          ref.current.scrollTop = ref.current.scrollHeight;
      }}
    >
      <summary>
        <Activity />
        Execution timeline <small>{events.length} events</small>
        <ChevronRight />
      </summary>
      <div className="spread">
        <select
          aria-label="Filter activity"
          value={filter}
          onChange={(e) => set(e.target.value)}
        >
          {[
            "all",
            "orchestrator",
            "dataset_discovery",
            "data_analyst",
            "ml_experimentation",
            "research_reporting",
            "warning",
            "failed",
          ].map((a) => (
            <option key={a} value={a}>
              {asText(a)}
            </option>
          ))}
        </select>
        <label>
          <input
            type="checkbox"
            checked={follow}
            onChange={(e) => {
              atEnd.current = true;
              check(e.target.checked);
            }}
          />{" "}
          Auto-scroll
        </label>
      </div>
      <div
        className="feed"
        ref={ref}
        onScroll={(e) => {
          const el = e.currentTarget;
          atEnd.current = el.scrollHeight - el.scrollTop - el.clientHeight < 55;
        }}
      >
        {groups.map((g) =>
          g.length === 1 ? (
            item(g[0])
          ) : (
            <details key={g[0].id}>
              <summary>
                {g[0].details.model} · {g.length} trials
              </summary>
              {g.map(item)}
            </details>
          ),
        )}
        {!groups.length && <Empty>No matching events.</Empty>}
      </div>
    </details>
  );
}
