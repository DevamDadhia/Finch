import { useState } from "react";
import { motion } from "framer-motion";
import {
  ArrowUpDown,
  Database,
  Medal,
  ChevronRight,
  AlertTriangle,
} from "lucide-react";
import {
  ResponsiveContainer,
  BarChart,
  LineChart,
  Line,
  Bar,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  Legend,
} from "recharts";
import {
  clean,
  finished,
  fmt,
  type Data,
  type Task,
  type Run,
  type EventItem,
} from "./api";
import { Empty, External, Export, Exports } from "./shared";

type Props = {
  tab: number;
  task: Task;
  run: Run | null;
  events: EventItem[];
  previous: boolean;
  duration?: number;
  pick: (i: number) => void;
};
function Facts({ values }: { values: Record<string, unknown> }) {
  return (
    <div className="facts">
      {Object.entries(values)
        .filter(([, v]) => v != null)
        .map(([k, v]) => (
          <div key={k}>
            <small>{k}</small>
            <b>{clean(v)}</b>
          </div>
        ))}
    </div>
  );
}
function Detail({ title, data }: { title: string; data: unknown }) {
  if (!data || !Object.keys(data).length) return null;
  return (
    <details className="fold">
      <summary>{title}</summary>
      <pre>
        {JSON.stringify(
          data,
          (k, v) =>
            /path|reasoning|traceback|token|password/i.test(k)
              ? undefined
              : typeof v === "string"
                ? clean(v)
                : v,
          2,
        )}
      </pre>
    </details>
  );
}
function Chart({
  title,
  data,
  lines,
  bars = ["Value"],
  unit = "",
}: {
  title: string;
  data: Data[];
  lines?: string[];
  bars?: string[];
  unit?: string;
}) {
  if (!data.length) return null;
  const colors = ["#0c8c83", "#339fda", "#233d62"];
  const axes = (
    <CartesianGrid vertical={false} stroke="#e6edf2" strokeDasharray="3 4" />
  );
  const x = (
    <XAxis
      dataKey="name"
      axisLine={false}
      tickLine={false}
      minTickGap={8}
      tick={{ fontSize: 11, fill: "#536b83" }}
      tickFormatter={(s) => String(s).slice(0, 20)}
    />
  );
  const y = (
    <YAxis
      width={45}
      axisLine={false}
      tickLine={false}
      tick={{ fontSize: 11 }}
      unit={unit}
      domain={lines ? ["auto", "auto"] : [0, "auto"]}
    />
  );
  return (
    <section className="chart">
      <h3>{title}</h3>
      <ResponsiveContainer width="100%" height={225} minWidth={0}>
        {lines ? (
          <LineChart data={data} margin={{ top: 15, right: 18 }}>
            {axes}
            {x}
            {y}
            <Tooltip />
            <Legend iconType="circle" />
            {lines.map((l, i) => (
              <Line
                key={l}
                dataKey={l}
                strokeWidth={2.4}
                type="linear"
                stroke={colors[i]}
                dot={{ r: 3 }}
                isAnimationActive={false}
              />
            ))}
          </LineChart>
        ) : (
          <BarChart data={data} margin={{ top: 10, right: 12 }}>
            {axes}
            {x}
            {y}
            <Tooltip />
            {bars.length > 1 && <Legend iconType="circle" />}
            {bars.map((l, i) => (
              <Bar
                key={l}
                dataKey={l}
                unit={unit}
                fill={colors[i]}
                radius={[5, 5, 0, 0]}
                maxBarSize={55}
                isAnimationActive={false}
              />
            ))}
          </BarChart>
        )}
      </ResponsiveContainer>
    </section>
  );
}
const metrics: Record<string, string> = {
  model: "Algorithm",
  cv_f1_mean: "CV F1",
  cv_f1_std: "CV SD",
  cv_stability: "Stability",
  test_accuracy: "Accuracy",
  test_precision: "Precision",
  test_recall: "Recall",
  test_f1_score: "Test F1",
  test_roc_auc: "ROC AUC",
};
function Bench({ rows, winner }: { rows: Data[]; winner?: string }) {
  const [field, sort] = useState("cv_f1_mean"),
    [desc, reverse] = useState(true);
  const sorted = [...rows].sort(
    (a, b) =>
      (desc ? -1 : 1) *
      (typeof a[field] === "number"
        ? a[field] - b[field]
        : String(a[field]).localeCompare(String(b[field]))),
  );
  return (
    <>
      <h3>Model benchmarks</h3>
      <div className="tablewrap">
        <table>
          <thead>
            <tr>
              {Object.entries(metrics).map(([k, label]) => (
                <th
                  key={k}
                  aria-sort={
                    field === k ? (desc ? "descending" : "ascending") : "none"
                  }
                >
                  <button
                    onClick={() => {
                      sort(k);
                      reverse(field === k ? !desc : k !== "model");
                    }}
                  >
                    {label}
                    <ArrowUpDown />
                  </button>
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {sorted.map((m) => (
              <tr className={winner === m.model ? "winner" : ""} key={m.model}>
                {Object.keys(metrics).map((k) => (
                  <td key={k}>
                    {k === "model" && winner === m.model && <Medal />}
                    {typeof m[k] === "string" ? m[k] : fmt(m[k])}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <small>
        Selection uses mean cross-validation F1. The remaining performance
        columns use held-out test data.
      </small>
    </>
  );
}
function Optimization({
  events,
  run,
}: {
  events: EventItem[];
  run: Run | null;
}) {
  const studies = events.filter((e) => e.action.startsWith("optimization_"));
  const [pinned, pin] = useState("");
  const options = ["Logistic Regression", "Random Forest"];
  const model = pinned || studies.at(-1)?.details.model || options[0];
  const relevant = studies.filter((e) => e.details.model === model);
  const trials = relevant
    .filter((e) => e.action === "optimization_trial")
    .map((e) => e.details);
  const last = trials.at(-1),
    total = last?.total_trials ?? relevant[0]?.details.total_trials;
  const saved =
    run?.optimization?.[model.toLowerCase().replaceAll(" ", "_")] ||
    relevant.findLast((e) => e.action === "optimization_completed")?.details;
  const best = trials
    .filter((t) => typeof t.cv_f1 === "number")
    .sort((a, b) => b.cv_f1 - a.cv_f1)[0];
  return (
    <section className="box stack">
      <div className="spread">
        <h3>Optuna search</h3>
        <select
          aria-label="Optimization study"
          value={model}
          onChange={(e) => pin(e.target.value)}
        >
          {options.map((m) => (
            <option key={m}>{m}</option>
          ))}
        </select>
      </div>
      {pinned && (
        <button className="link" onClick={() => pin("")}>
          Follow latest study
        </button>
      )}
      {!last && !saved ? (
        <p>
          {total
            ? "Waiting for the first of " + total + " trials."
            : "No study recorded for this algorithm yet."}
        </p>
      ) : (
        <>
          <Facts
            values={{
              Trials: total
                ? (last?.trial ?? 0) + " / " + total
                : saved?.trials,
              "Best CV F1": fmt(saved?.best_cv_f1 ?? last?.best_cv_f1),
              "Latest CV F1": last && fmt(last.cv_f1),
              Failed:
                last && trials.filter((t) => t.trial_state === "FAIL").length,
            }}
          />
          {last && total > 0 && (
            <progress
              max={total}
              value={last.trial}
              aria-label="Study progress"
            />
          )}
          <Chart
            title="F1 by trial"
            lines={["Trial F1", "Best so far"]}
            data={trials.map((t) => ({
              name: t.trial,
              "Trial F1": t.cv_f1,
              "Best so far": t.best_cv_f1,
            }))}
          />
          <Detail
            title="Best parameters"
            data={saved?.best_params ?? best?.parameters}
          />
        </>
      )}
    </section>
  );
}

export default function Stage({
  tab,
  task,
  run,
  events,
  previous,
  duration,
  pick,
}: Props) {
  const latest = (action: string) =>
    events.findLast((e) => e.action === action)?.details;
  const ds = previous
    ? null
    : task.selected_dataset || latest("dataset_selected");
  const candidates: Data[] = latest("ranking_completed")?.candidates || [];
  const profile = run?.data_profile || latest("dataset_profiled") || {};
  const quality = run?.data_quality || latest("quality_checked") || {};
  const leakage = run?.leakage_analysis || latest("leakage_checked");
  const meta = run?.structured_report || {};
  const target = latest("target_detected");
  const split =
    latest("training_data_validated") || latest("dataset_split_completed");
  const rows: Data[] =
    run?.experiment_results ||
    events.filter((e) => e.action === "model_evaluated").map((e) => e.details);
  const winner = run?.best_model?.name || latest("best_model_selected")?.model;
  const m =
    run?.best_model?.metrics || latest("best_model_selected")?.metrics || {};
  const chartRows = rows.map((v) => ({
    name: v.model
      .replace("Tuned ", "")
      .replace("Logistic Regression", "Logistic"),
    "CV F1": v.cv_f1_mean,
    "Test F1": v.test_f1_score,
    Precision: v.test_precision,
    Recall: v.test_recall,
  }));
  const num = (o?: Data) =>
    Object.entries(o || {}).map(([name, Value]) => ({ name, Value }));
  const missing = num(quality.missing_values).filter((t) => t.Value > 0);
  const types: Data = {};
  for (const t of Object.values(profile.data_types || {}))
    types[String(t)] = (types[String(t)] || 0) + 1;
  const idle = (
    <Empty>
      {task.status === "failed"
        ? "This stage has no recorded output."
        : "No results recorded for this stage yet."}
    </Empty>
  );
  return (
    <motion.div
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      className="stack"
    >
      {tab === 0 && (
        <>
          <div className="sectionTitle">
            <h2>Dataset discovery</h2>
            <small>Kaggle & Hugging Face</small>
          </div>
          {ds && (
            <section className="hero">
              <div className="row">
                <Database />
                Selected dataset
              </div>
              <h2>{ds.title || ds.dataset || ds.id}</h2>
              <p>
                {ds.source} · {ds.id}
              </p>
              <External url={ds.url} />
            </section>
          )}
          {events
            .filter((e) => e.action === "search_completed")
            .map((e) => (
              <div key={e.id} className="spread strip">
                <span>{e.details.query}</span>
                <code>{e.details.count} results</code>
              </div>
            ))}
          {!!candidates.length && (
            <>
              <h3>Shortlisted datasets</h3>
              <small>Ranked by keyword relevance and popularity</small>
              {candidates.map((d) => (
                <div className="spread strip" key={d.source + d.id}>
                  <div>
                    <b>{d.title}</b>
                    <small>
                      {d.source} · {d.id}
                    </small>
                  </div>
                  {typeof d.relevance_score === "number" && (
                    <code>{(d.relevance_score * 100).toFixed(1)}% match</code>
                  )}
                </div>
              ))}
            </>
          )}
          {events
            .filter((e) =>
              [
                "dataset_downloading",
                "dataset_validation",
                "dataset_validated",
                "candidate_rejected",
              ].includes(e.action),
            )
            .map((e) => (
              <p
                className={e.status === "warning" ? "warning" : "subtle"}
                key={e.id}
              >
                {clean(e.message)} {e.status === "warning" && e.details.dataset}
              </p>
            ))}
          {!ds && !events.length && idle}
        </>
      )}
      {tab === 1 && (
        <>
          <h2>Data analysis</h2>
          <Facts
            values={{
              Rows: profile.rows ?? quality.total_rows,
              Columns: profile.columns ?? quality.total_columns,
              Target: run?.target_column ?? target?.target_column,
              "Positive class": run?.positive_label ?? target?.positive_label,
              "Duplicate rows": quality.duplicate_rows,
              "Missing cells":
                quality.missing_values &&
                num(quality.missing_values).reduce((a, b) => a + b.Value, 0),
            }}
          />
          {(quality.quality_warnings || []).map((msg: string) => (
            <div className="warning" key={msg}>
              <AlertTriangle />
              {clean(msg)}
            </div>
          ))}
          {leakage && (
            <div
              className={
                leakage.potential_leakage_detected ? "warning" : "note"
              }
            >
              {leakage.potential_leakage_detected
                ? "Potential leakage flagged. Review these columns."
                : "No leakage flagged by the automated column checks."}
            </div>
          )}
          <Chart
            title="Class distribution"
            data={num(quality.target_analysis?.class_distribution)}
            unit="%"
          />
          <Chart title="Missing cells by feature" data={missing} />
          <Chart title="Feature types" data={num(types)} />
          <Detail title="Column types" data={profile.data_types} />
          <Detail title="Numerical summary" data={profile.numerical_summary} />
          <Detail title="Leakage checks" data={leakage} />
          <Detail
            title="Dataset fingerprint"
            data={
              meta.dataset_fingerprint ||
              run?.reproducibility?.dataset_fingerprint
            }
          />
          {!profile.rows && !quality.total_rows && idle}
        </>
      )}
      {tab === 2 && (
        <>
          <h2>ML experiments</h2>
          <Facts
            values={{
              Training: split?.training_rows,
              Testing: split?.testing_rows,
              Features: split?.features,
              Folds: split?.cv_folds ?? run?.reproducibility?.cv_folds,
            }}
          />
          <Optimization events={events} run={run} />
          {rows.map((r) => (
            <section key={r.model} className="box stack">
              <div className="spread">
                <h3>{r.model}</h3>
                {r.model === winner && (
                  <span className="status ok">Selected</span>
                )}
              </div>
              <Facts
                values={{
                  "CV F1": fmt(r.cv_f1_mean),
                  "Test F1": fmt(r.test_f1_score),
                  "ROC AUC": fmt(r.test_roc_auc),
                }}
              />
              {run && winner === r.model && <Export run={run} index={1} />}
            </section>
          ))}
          {!!rows.length && <Bench rows={rows} winner={winner} />}
        </>
      )}
      {tab === 3 &&
        (rows.length ? (
          <>
            <h2>Model evaluation</h2>
            <Bench rows={rows} winner={winner} />
            <Chart
              title="Holdout precision and recall"
              data={chartRows}
              bars={["Precision", "Recall"]}
            />
            {rows.map((r) => (
              <Chart
                key={r.model}
                title={r.model + " · fold stability"}
                data={(r.cv_f1_scores || []).map((n: number, i: number) => ({
                  name: "Fold " + (i + 1),
                  F1: n,
                }))}
                bars={["F1"]}
              />
            ))}
            {run && (
              <div className="box stack">
                <h3>Evaluation plots</h3>
                <p>
                  Open the report for available confusion matrices, ROC and
                  precision-recall curves, and feature importance.
                </p>
                <Export run={run} index={2} />
              </div>
            )}
          </>
        ) : (
          idle
        ))}
      {tab === 4 &&
        (run ? (
          <>
            <section className="hero">
              <div className="row">
                <Medal />
                Selected model
              </div>
              <h2>{winner}</h2>
              <p>{task.problem_description}</p>
              <small>
                {ds?.title || ds?.dataset || "Run #" + run.result_id} ·{" "}
                {rows.length} models evaluated{" "}
                {typeof duration === "number"
                  ? " · " + Math.round(duration) + "s"
                  : ""}
              </small>
            </section>
            <Facts
              values={{
                "Mean CV F1": fmt(m.cv_f1_mean),
                "Test F1": fmt(m.test_f1_score),
                Precision: fmt(m.test_precision),
                Recall: fmt(m.test_recall),
                "ROC AUC": fmt(m.test_roc_auc),
                Accuracy: fmt(m.test_accuracy),
              }}
            />
            <h3>Research deliverables</h3>
            <Exports run={run} card />
            <h3>Key findings</h3>
            {(meta.findings || [])
              .slice(0, 3)
              .map((text: string, i: number) => (
                <p key={i}>{clean(text)}</p>
              ))}
            {(quality.quality_warnings || []).map((s: string) => (
              <div key={s} className="warning">
                {clean(s)}
              </div>
            ))}
            {leakage?.potential_leakage_detected && (
              <div className="warning">
                Potential leakage detected. Inspect the analysis before using
                this model.
              </div>
            )}
            <Chart
              title="Cross-validation and holdout"
              data={chartRows}
              bars={["CV F1", "Test F1"]}
            />
            <Bench rows={rows} winner={winner} />
            <div className="row flex-wrap">
              {[1, 2, 3].map((i) => (
                <button className="chip" key={i} onClick={() => pick(i)}>
                  {["", "Data quality", "Optimization", "Evaluation"][i]}
                  <ChevronRight />
                </button>
              ))}
            </div>
            <h3>Limitations and recommendations</h3>
            {(meta.limitations || []).map((v: string) => (
              <p key={v}>{clean(v)}</p>
            ))}
            <p>{clean(meta.recommendation)}</p>
            <Detail title="Reproducibility" data={run.reproducibility} />
            <Detail title="Validation checks" data={meta.validation} />
            {meta.findings?.length > 3 && (
              <details className="fold">
                <summary>All research findings</summary>
                {meta.findings.map((s: string, i: number) => (
                  <p key={i}>{clean(s)}</p>
                ))}
              </details>
            )}
          </>
        ) : (
          <Empty>
            {finished(task.status)
              ? "No saved result was found for this project. Older projects may only have local files."
              : task.status === "failed"
                ? "No completed result is available."
                : "Downloads unlock when research finishes."}
          </Empty>
        ))}
    </motion.div>
  );
}
