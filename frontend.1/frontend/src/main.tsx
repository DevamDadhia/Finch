import { StrictMode, Suspense, lazy, useState, useEffect, useRef } from "react";
import { createRoot } from "react-dom/client";
import {
  BrowserRouter,
  Routes,
  Route,
  useNavigate,
  useLocation,
  Navigate,
} from "react-router-dom";
import { motion, MotionConfig } from "framer-motion";
import {
  PanelLeft,
  SquarePen,
  LibraryBig,
  Database,
  FlaskConical,
  FileText,
  Settings,
  Search,
  LogOut,
  Menu,
  ArrowUp,
  ArrowRight,
  ArrowUpRight,
  ChevronRight,
  LayoutGrid,
  Rows3,
  Users,
  CreditCard,
  Ship,
  ShieldCheck,
  RefreshCw,
  X,
  Command,
  LoaderCircle,
  Microscope,
} from "lucide-react";
import type { Session } from "@supabase/supabase-js";
import {
  auth,
  api,
  base,
  date,
  fmt,
  finished,
  isLive,
  type Task,
  type Run,
} from "./api";
import Login, { Bird } from "./Login";
import { Status, Empty } from "./shared";
import "@fontsource-variable/inter";
import "./style.css";
const Workspace = lazy(() => import("./Workspace"));
const sections = [
  "Discovery",
  "Analysis",
  "Experiments",
  "Evaluation",
  "Results",
];
const links = [
  ["New research", SquarePen, "/"],
  ["Research library", LibraryBig, "/library"],
  ["Datasets", Database, "0"],
  ["Experiments", FlaskConical, "2"],
  ["Reports", FileText, "4"],
] as const;
const suggestions = [
  [
    "Customer churn",
    Users,
    "Predict whether a customer will leave a subscription service using account and usage information.",
  ],
  [
    "Fraud detection",
    CreditCard,
    "Detect fraudulent credit card transactions with a labelled binary classification dataset.",
  ],
  [
    "Titanic survival",
    Ship,
    "Predict passenger survival on the Titanic using a small labelled dataset with Survived as the target.",
  ],
  [
    "Phishing URLs",
    ShieldCheck,
    "Classify phishing and legitimate URLs using labelled URL features.",
  ],
] as const;
type Go = (path: string) => void;

function Gate() {
  const [session, setSession] = useState<Session | null>(),
    [error, setError] = useState(false);
  useEffect(() => {
    if (!auth) {
      setSession(null);
      return;
    }
    const { data } = auth.auth.onAuthStateChange((_, s) => {
      if (s) {
        const path = sessionStorage.getItem("finch-return");
        sessionStorage.removeItem("finch-return");
        if (path && /^\/(library|research\/\d+|settings)(\?|$)/.test(path))
          history.replaceState(null, "", path);
      }
      setSession(s);
    });
    auth.auth
      .getSession()
      .then((r) => setSession(r.data.session))
      .catch(() => setError(true));
    return () => data.subscription.unsubscribe();
  }, []);
  if (error)
    return (
      <Empty>
        Sign-in failed. <button onClick={() => location.reload()}>Retry</button>
      </Empty>
    );
  if (session === undefined)
    return (
      <div className="loading">
        <Bird size={72} />
      </div>
    );
  return session ? (
    <BrowserRouter>
      <Shell key={session.user.id} session={session} />
    </BrowserRouter>
  ) : (
    <Login />
  );
}

function Shell({ session }: { session: Session }) {
  const nav = useNavigate(),
    loc = useLocation();
  const [tasks, setTasks] = useState<Task[]>([]),
    [online, health] = useState<boolean | null>(null),
    [issue, warn] = useState(""),
    [ready, setReady] = useState(false);
  const [wide, expand] = useState(false),
    [mobile, drawer] = useState(false),
    [palette, show] = useState(false),
    [starting, lock] = useState(false);
  const current = Number(loc.pathname.split("/")[2]),
    active = tasks.find((t) => t.id === current);
  const [last, remember] = useState(0),
    pending = useRef(false),
    seq = useRef(0);
  const [submitting, setSubmitting] = useState<number>();
  const [outcome, signal] = useState({ id: 0, message: "", time: 0 });
  const user = session.user,
    name = String(
      user.user_metadata.full_name || user.email?.split("@")[0] || "Researcher",
    );
  function upsert(t: Task) {
    setTasks((prev) =>
      prev.some((v) => v.id === t.id)
        ? prev.map((v) => (v.id === t.id ? t : v))
        : [t, ...prev],
    );
  }
  async function reload() {
    const n = ++seq.current;
    try {
      const r = await api.list();
      if (n === seq.current) {
        setTasks(r);
        warn("");
      }
    } catch (e) {
      if (n === seq.current) warn((e as Error).message);
    } finally {
      setReady(true);
    }
  }
  useEffect(() => {
    const c = new AbortController();
    const check = () =>
      api
        .health(c.signal)
        .then((r) => health(r.status === "healthy"))
        .catch(() => health(false));
    check();
    reload();
    const timer = setInterval(check, 30000);
    return () => {
      c.abort();
      clearInterval(timer);
    };
  }, []);
  useEffect(() => {
    if (current) remember(current);
    drawer(false);
    show(false);
  }, [loc]);
  useEffect(() => {
    if (current || !tasks.some((t) => isLive(t.status))) return;
    const timer = setTimeout(reload, 8000);
    return () => clearTimeout(timer);
  }, [tasks, current]);
  useEffect(() => {
    function keyboard(e: KeyboardEvent) {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
        e.preventDefault();
        show((v) => !v);
      }
      if (e.key === "Escape") {
        show(false);
        drawer(false);
      }
    }
    window.addEventListener("keydown", keyboard);
    return () => window.removeEventListener("keydown", keyboard);
  }, []);
  const focus =
    active ||
    tasks.find((t) => t.id === last) ||
    tasks.find((t) => isLive(t.status)) ||
    tasks[0];
  const go: Go = (path) => {
    show(false);
    drawer(false);
    if (path.startsWith("/")) nav(path);
    else if (focus) nav("/research/" + focus.id + "?stage=" + path);
    else nav("/library");
  };
  async function submit(prompt: string) {
    if (pending.current || !prompt.trim()) return;
    pending.current = true;
    lock(true);
    warn("");
    try {
      const t = await api.create(prompt.trim());
      ++seq.current;
      upsert(t);
      setSubmitting(t.id);
      go("/research/" + t.id);
      api
        .run(t.id)
        .then((r) =>
          signal({
            id: t.id,
            time: Date.now(),
            message: finished(r.status) ? "" : "Check the latest activity.",
          }),
        )
        .catch((e) =>
          signal({ id: t.id, time: Date.now(), message: e.message }),
        )
        .finally(() => {
          setSubmitting((i) => (i === t.id ? undefined : i));
          reload();
        });
    } catch (e) {
      warn((e as Error).message);
    } finally {
      pending.current = false;
      lock(false);
    }
  }
  const stage = new URLSearchParams(loc.search).get("stage");
  const label = current
    ? active?.title || "Research workspace"
    : loc.pathname === "/library"
      ? "Research library"
      : loc.pathname === "/settings"
        ? "Settings"
        : "Workspace";
  const toggle = () =>
    matchMedia("(max-width: 850px)").matches ? drawer(!mobile) : expand(!wide);
  return (
    <div
      className={"shell " + (wide ? "wide " : "") + (mobile ? "mobile" : "")}
    >
      {mobile && (
        <button
          aria-label="Close navigation"
          className="veil"
          onClick={toggle}
        />
      )}
      <aside className="rail">
        <button
          className="brand"
          onClick={() => go("/")}
          aria-label="Finch home"
        >
          <Bird size={36} />
          <span>Finch</span>
        </button>
        <button
          className="railBtn"
          onClick={toggle}
          title="Toggle sidebar"
          aria-label="Toggle sidebar"
        >
          <PanelLeft />
          <span>Collapse</span>
        </button>
        <hr />
        {links.map(([title, Icon, path]) => (
          <button
            className={
              "railBtn " +
              (path === "/" ? "create " : "") +
              (path === loc.pathname || (!!current && path === stage)
                ? "chosen"
                : "")
            }
            key={title}
            title={title}
            aria-label={title}
            onClick={() => go(path)}
          >
            <Icon />
            <span>{title}</span>
          </button>
        ))}
        <div className="grow" />
        <button
          className="railBtn"
          onClick={() => go("/settings")}
          title="Settings"
          aria-label="Settings"
        >
          <Settings />
          <span>Settings</span>
        </button>
        <button
          className="railBtn"
          onClick={() => auth?.auth.signOut()}
          title="Sign out"
          aria-label="Sign out"
        >
          <LogOut />
          <span>Sign out</span>
        </button>
      </aside>
      <div className="shellBody">
        <header className="top">
          <button
            className="icon burger"
            aria-label="Open menu"
            onClick={toggle}
          >
            <Menu />
          </button>
          <button className="word" onClick={() => go("/")}>
            Finch
          </button>
          <ChevronRight className="crumb" />
          <span className="truncate">{label}</span>
          {active && <Status value={active.status} />}
          <div className="grow" />
          <span className={"connection " + (online === false ? "down" : "")}>
            <i />
            {online === null
              ? "Connecting"
              : online
                ? "Backend online"
                : "Offline"}
          </span>
          <button
            className="command"
            title="Search or run command"
            aria-label="Open command palette"
            onClick={() => show(true)}
          >
            <Search />
            <span>Search</span>
            <kbd>Ctrl K</kbd>
          </button>
          <button
            className="avatar"
            title={name}
            onClick={() => go("/settings")}
          >
            {name.slice(0, 1).toUpperCase()}
          </button>
        </header>
        {issue && (
          <div role="alert" className="warning">
            {issue} <button onClick={reload}>Retry connection</button>
          </div>
        )}
        <Suspense fallback={<Empty>Opening research…</Empty>}>
          <Routes>
            <Route
              path="/"
              element={
                <Home
                  name={name.split(" ")[0]}
                  tasks={tasks}
                  go={go}
                  onSubmit={submit}
                  busy={starting}
                />
              }
            />
            <Route
              path="/library"
              element={
                <Library tasks={tasks} ready={ready} go={go} refresh={reload} />
              }
            />
            <Route
              path="/settings"
              element={
                <main className="page narrow">
                  <h1>Settings</h1>
                  <section className="box stack">
                    <h2>{name}</h2>
                    <p>{user.email}</p>
                    <div>Signed in with Google</div>
                    <button
                      className="btn"
                      onClick={() => auth?.auth.signOut()}
                    >
                      <LogOut />
                      Sign out
                    </button>
                  </section>
                  <section className="box stack">
                    <h2>Connection</h2>
                    <p>{base}</p>
                    <p>
                      Finch uses the connected server’s task list. Use a private
                      server until backend access controls are enabled.
                    </p>
                    <button className="btn" onClick={() => show(true)}>
                      <Command />
                      Quick actions
                    </button>
                  </section>
                </main>
              }
            />
            <Route
              path="/research/:id"
              element={
                current > 0 ? (
                  <Workspace
                    key={current}
                    id={current}
                    task={active}
                    update={upsert}
                    pending={submitting === current}
                    outcome={outcome.id === current ? outcome : undefined}
                    go={go}
                  />
                ) : (
                  <Navigate to="/library" />
                )
              }
            />
            <Route path="*" element={<Navigate to="/" replace />} />
          </Routes>
        </Suspense>
      </div>
      {palette && <Palette tasks={tasks} go={go} close={() => show(false)} />}
    </div>
  );
}

function Home({
  name,
  tasks,
  go,
  onSubmit,
  busy,
}: {
  name: string;
  tasks: Task[];
  go: Go;
  onSubmit: (q: string) => void;
  busy: boolean;
}) {
  const [q, set] = useState(""),
    ref = useRef<HTMLTextAreaElement>(null);
  useEffect(() => {
    const e = ref.current!;
    e.style.height = "auto";
    e.style.height = Math.min(200, e.scrollHeight) + "px";
  }, [q]);
  const hour = new Date().getHours();
  return (
    <main className="home">
      <motion.div
        initial={{ opacity: 0, y: 8 }}
        animate={{ opacity: 1, y: 0 }}
        className="intro"
      >
        <Bird size={72} />
        <div className="greeting">
          Good {hour < 12 ? "morning" : hour < 18 ? "afternoon" : "evening"},{" "}
          {name}.
        </div>
        <h1>
          What should we <em>predict today?</em>
        </h1>
        <p>
          Describe a binary classification problem. Finch will find the data,
          train models and explain the results.
        </p>
      </motion.div>
      <motion.form
        layoutId="composer"
        className="composer"
        onSubmit={(e) => {
          e.preventDefault();
          onSubmit(q);
        }}
      >
        <textarea
          ref={ref}
          maxLength={4000}
          value={q}
          onChange={(e) => set(e.target.value)}
          aria-label="Research problem"
          placeholder="Describe a machine learning problem…"
          rows={2}
          onKeyDown={(e) => {
            if (
              e.key === "Enter" &&
              !e.shiftKey &&
              !e.nativeEvent.isComposing
            ) {
              e.preventDefault();
              e.currentTarget.form?.requestSubmit();
            }
          }}
        />
        <div className="spread">
          <div className="row subtle">
            <Microscope />
            Autonomous research
          </div>
          <button
            className="send"
            title="Start research"
            aria-label="Start research"
            disabled={!q.trim() || busy}
          >
            {busy ? <LoaderCircle className="spin" /> : <ArrowUp />}
          </button>
        </div>
      </motion.form>
      <div className="ideas">
        {suggestions.map(([text, Icon, value]) => (
          <button
            key={text}
            onClick={() => {
              set(value);
              ref.current?.focus();
            }}
          >
            <Icon />
            {text}
          </button>
        ))}
      </div>
      {tasks.length > 0 && (
        <section className="recent">
          <div className="spread">
            <h3>Recent research</h3>
            <button className="link" onClick={() => go("/library")}>
              View library
              <ArrowRight />
            </button>
          </div>
          <div className="cards">
            {tasks.slice(0, 3).map((t) => (
              <Project key={t.id} t={t} go={go} />
            ))}
          </div>
        </section>
      )}
    </main>
  );
}

function Project({ t, go, run }: { t: Task; go: Go; run?: Run }) {
  return (
    <button className="project" onClick={() => go("/research/" + t.id)}>
      <div className="spread">
        <Status value={t.status} />
        <ArrowUpRight />
      </div>
      <h3>{t.title}</h3>
      <p className="line-clamp-2">
        {t.selected_dataset?.title || t.problem_description}
      </p>
      <small>
        {run?.best_model
          ? run.best_model.name +
            " · F1 " +
            fmt(run.best_model.metrics?.test_f1_score)
          : date(t.created_at)}
      </small>
    </button>
  );
}
function Library({
  tasks,
  ready,
  go,
  refresh,
}: {
  tasks: Task[];
  ready: boolean;
  go: Go;
  refresh: () => void;
}) {
  const [q, set] = useState(""),
    [filter, choose] = useState("all"),
    [grid, view] = useState(true),
    [sort, order] = useState("Recent"),
    [page, show] = useState(0);
  const [results, cache] = useState<Record<number, Run | null>>({});
  const [generation, bump] = useState(0);
  const items = tasks.filter(
    (t) =>
      (t.title + " " + t.problem_description)
        .toLowerCase()
        .includes(q.toLowerCase()) &&
      (filter === "all" ||
        (filter === "active"
          ? isLive(t.status)
          : filter === "completed"
            ? finished(t.status)
            : t.status === filter)),
  );
  items.sort((a, b) =>
    sort === "Title"
      ? a.title.localeCompare(b.title)
      : sort === "Oldest"
        ? a.id - b.id
        : b.id - a.id,
  );
  const visible = items.slice(page * 9, page * 9 + 9);
  const ids = visible
    .filter((t) => finished(t.status))
    .map((t) => t.id)
    .join(",");
  useEffect(() => {
    const c = new AbortController();
    for (const id of ids.split(",").filter(Boolean).map(Number))
      if (!(id in results))
        api
          .result(id, undefined, c.signal)
          .then((r) => {
            if (!c.signal.aborted) cache((v) => ({ ...v, [id]: r }));
          })
          .catch(() => {});
    return () => c.abort();
  }, [ids, generation]);
  return (
    <main className="page">
      <div className="spread">
        <h1>Research library</h1>
        <button className="primary" onClick={() => go("/")}>
          <SquarePen />
          New research
        </button>
      </div>
      <div className="tools">
        <input
          type="search"
          placeholder="Search projects"
          aria-label="Search projects"
          value={q}
          onChange={(e) => {
            set(e.target.value);
            show(0);
          }}
        />
        <select
          aria-label="Filter by status"
          value={filter}
          onChange={(e) => {
            choose(e.target.value);
            show(0);
          }}
        >
          <option value="all">All statuses</option>
          <option value="active">Active</option>
          <option value="completed">Completed</option>
          <option value="failed">Failed</option>
        </select>
        <select
          aria-label="Sort projects"
          value={sort}
          onChange={(e) => {
            order(e.target.value);
            show(0);
          }}
        >
          <option>Recent</option>
          <option>Oldest</option>
          <option>Title</option>
        </select>
        <button
          className="icon"
          aria-label="Refresh library"
          onClick={() => {
            cache({});
            bump((x) => x + 1);
            refresh();
          }}
        >
          <RefreshCw />
        </button>
        <button
          className="icon"
          aria-label="Toggle layout"
          onClick={() => view(!grid)}
        >
          {grid ? <Rows3 /> : <LayoutGrid />}
        </button>
      </div>
      {!visible.length ? (
        <Empty>{ready ? "No matching research." : "Loading research…"}</Empty>
      ) : grid ? (
        <div className="cards">
          {visible.map((t) => (
            <Project
              t={t}
              key={t.id}
              go={go}
              run={results[t.id] || undefined}
            />
          ))}
        </div>
      ) : (
        <div className="tablewrap">
          <table>
            <thead>
              <tr>
                {["Research", "Status", "Created", "Model", "Test F1"].map(
                  (v) => (
                    <th key={v}>{v}</th>
                  ),
                )}
              </tr>
            </thead>
            <tbody>
              {visible.map((t) => (
                <tr key={t.id}>
                  <td>
                    <button
                      className="link"
                      onClick={() => go("/research/" + t.id)}
                    >
                      {t.title}
                    </button>
                  </td>
                  <td>
                    <Status value={t.status} />
                  </td>
                  <td>{date(t.created_at)}</td>
                  <td>{results[t.id]?.best_model?.name || "—"}</td>
                  <td>
                    {fmt(results[t.id]?.best_model?.metrics?.test_f1_score)}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      {items.length > 9 && (
        <div className="spread">
          <button
            className="btn"
            disabled={!page}
            onClick={() => show(page - 1)}
          >
            Previous
          </button>
          {page + 1} / {Math.ceil(items.length / 9)}
          <button
            className="btn"
            disabled={items.length <= (page + 1) * 9}
            onClick={() => show(page + 1)}
          >
            Next
          </button>
        </div>
      )}
    </main>
  );
}

function Palette({
  tasks,
  go,
  close,
}: {
  tasks: Task[];
  go: Go;
  close: () => void;
}) {
  const [q, set] = useState(""),
    [i, pos] = useState(0),
    ref = useRef<HTMLDialogElement>(null);
  const options = [
    ...links.map(([name, , path]) => ({ name, path })),
    { name: "Settings", path: "/settings" },
    { name: "Downloads", path: "4" },
    ...sections.map((name, i) => ({
      name: "Explore " + name,
      path: String(i),
    })),
    ...tasks.map((t) => ({ name: t.title, path: "/research/" + t.id })),
  ]
    .filter((x) => x.name.toLowerCase().includes(q.toLowerCase()))
    .slice(0, 12);
  useEffect(() => {
    ref.current?.showModal();
  }, []);
  useEffect(() => {
    ref.current?.querySelector(".pick")?.scrollIntoView({ block: "nearest" });
  }, [i]);
  return (
    <dialog
      className="palette"
      ref={ref}
      onCancel={close}
      onClick={(e) => {
        if (e.target === ref.current) close();
      }}
      onKeyDown={(e) => {
        if (!options.length) return;
        if (e.key === "ArrowDown" || e.key === "ArrowUp") {
          e.preventDefault();
          pos(
            (i + (e.key === "ArrowDown" ? 1 : -1) + options.length) %
              options.length,
          );
        }
        if (e.key === "Enter" && e.target instanceof HTMLInputElement)
          go(options[i].path);
      }}
    >
      <section>
        <div className="row">
          <Search />
          <input
            autoFocus
            placeholder="Search projects and actions…"
            value={q}
            onChange={(e) => {
              set(e.target.value);
              pos(0);
            }}
          />
          <button aria-label="Dismiss" onClick={close}>
            <X />
          </button>
        </div>
        <div className="options">
          {options.map((o, j) => (
            <button
              key={j}
              className={i === j ? "pick" : ""}
              onClick={() => go(o.path)}
            >
              {o.name}
              <ChevronRight />
            </button>
          ))}
          {!options.length && <Empty>No results</Empty>}
        </div>
      </section>
    </dialog>
  );
}
createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <MotionConfig reducedMotion="user">
      <Gate />
    </MotionConfig>
  </StrictMode>,
);
