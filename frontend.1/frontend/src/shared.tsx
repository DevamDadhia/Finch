import { useEffect, useState } from "react";
import {
  ArrowUpRight,
  Code2,
  Download,
  Box,
  FileText,
  LoaderCircle,
  Check,
  Activity,
  AlertCircle,
} from "lucide-react";
import { api, asText, finished, isLive, type Run } from "./api";
export function Status({ value }: { value: string }) {
  const v = finished(value)
    ? "Completed"
    : value === "failed"
      ? "Failed"
      : isLive(value)
        ? value === "pending"
          ? "Pending"
          : "Running"
        : asText(value);
  return (
    <span
      className={
        "status " +
        (finished(value)
          ? "ok"
          : value === "failed"
            ? "bad"
            : isLive(value)
              ? "live"
              : "")
      }
    >
      {finished(value) ? (
        <Check />
      ) : value === "failed" ? (
        <AlertCircle />
      ) : (
        <Activity />
      )}
      {v}
    </span>
  );
}
export function Empty({ children }: { children: React.ReactNode }) {
  return (
    <div role="status" className="empty">
      {children}
    </div>
  );
}
export const files = [
  {
    file: "research_pipeline.py",
    name: "ML pipeline",
    tip: "Run with the original dataset and matching dependencies.",
    icon: Code2,
  },
  {
    file: "best_model.joblib",
    name: "Trained model",
    tip: "Includes preprocessing. Load only trusted files with compatible libraries.",
    icon: Box,
  },
  {
    file: "research_report.pdf",
    name: "Research report",
    tip: "Read the findings, methods and available evaluation plots.",
    icon: FileText,
  },
];
export function Export({
  run,
  index,
  card = false,
}: {
  run: Run;
  index: number;
  card?: boolean;
}) {
  const [status, set] = useState(""),
    { file, name, icon: Icon, tip } = files[index];
  useEffect(() => set(""), [run.result_id]);
  async function download() {
    set("busy");
    try {
      await api.download(run.task_id, run.result_id, file);
      set("Download started");
    } catch (e) {
      set((e as Error).message);
    }
  }
  return (
    <div className={card ? "downloadCard" : "downloadSmall"}>
      {card && (
        <>
          <div className="spread">
            <Icon />
            <code>.{file.split(".").pop()}</code>
          </div>
          <b>{name}</b>
          <p>{tip}</p>
        </>
      )}
      <button
        className="btn"
        onClick={download}
        disabled={status === "busy"}
        title={tip}
      >
        {status === "busy" ? <LoaderCircle className="spin" /> : <Download />}
        {card ? "Download" : name}
      </button>
      {status && status !== "busy" && <small role="status">{status}</small>}
    </div>
  );
}
export function Exports({ run, card = false }: { run: Run; card?: boolean }) {
  return (
    <div className={card ? "downloadGrid" : "row flex-wrap"}>
      {files.map((f, i) => (
        <Export key={f.file + run.result_id} run={run} index={i} card={card} />
      ))}
    </div>
  );
}
export function External({ url }: { url?: string }) {
  return url &&
    /^https:\/\/(www\.)?(kaggle\.com|huggingface\.co)\//i.test(url) ? (
    <a href={url} className="link" target="_blank" rel="noreferrer">
      Open source <ArrowUpRight />
    </a>
  ) : null;
}
