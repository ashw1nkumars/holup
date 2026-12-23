import { useState } from "react";
import rules from "../data/rules.json";
import {
  type FileReport,
  type Finding,
  type Rule,
  checksFor,
  formatBytes,
  formatCount,
  verdict,
  verdictLabel,
} from "../lib/report";
import { CheckIcon, ChevronIcon, CrossIcon, SeverityMark } from "./Icons";

const catalog = rules as Rule[];
const byId = new Map(catalog.map((r) => [r.id, r]));
const MAX_ROWS = 200;

export interface ReportProps {
  file: FileReport;
  toolVersion: string;
  tensors: number | null;
  keys: number | null;
}

function Row({ label, value }: { label: string; value: string }) {
  return (
    <div className="paper-row">
      <dt>{label}</dt>
      <dd>{value}</dd>
    </div>
  );
}

function FindingRow({ finding, id }: { finding: Finding; id: string }) {
  const [open, setOpen] = useState(false);
  const rule = byId.get(finding.rule_id);
  const panel = `${id}-panel`;
  return (
    <li className="finding">
      <button
        type="button"
        className="finding-button"
        aria-expanded={open}
        aria-controls={panel}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="finding-id">{finding.rule_id}</span>
        <span className="finding-sev">
          <SeverityMark severity={finding.severity} />
          {finding.severity}
        </span>
        <span className="finding-msg">{finding.message}</span>
        <span className="finding-loc">{finding.location ?? "file structure"}</span>
        <ChevronIcon />
      </button>
      {open && (
        <div className="finding-detail" id={panel}>
          <strong>{rule?.title ?? "No catalog entry for this id"}</strong>
          <p>{rule?.rationale ?? "This report mentions a rule that this site's catalog does not list."}</p>
        </div>
      )}
    </li>
  );
}

export function Report({ file, toolVersion, tensors, keys }: ReportProps) {
  const v = verdict(file.findings);
  const checks = checksFor(file.findings, catalog);
  const shown = file.findings.slice(0, MAX_ROWS);
  const n = file.findings.length;
  const stampWord = verdictLabel(v);

  return (
    <article className="paper" aria-label={`Inspection report for ${file.path}`}>
      <header className="paper-head">
        <h3>INSPECTION REPORT</h3>
        <span className="paper-tool">holup {toolVersion}</span>
      </header>
      <dl className="paper-meta">
        <Row label="file" value={file.path} />
        <Row label="size" value={formatBytes(file.size)} />
        <Row label="format" value={file.gguf_version === null ? "not readable" : `GGUF v${file.gguf_version}`} />
        <Row label="tensors" value={tensors === null ? "n/a" : formatCount(tensors)} />
        <Row label="keys" value={keys === null ? "n/a" : formatCount(keys)} />
      </dl>

      <h4 className="paper-label">CHECKS</h4>
      <ul className="checks">
        {checks.map((c) => (
          <li key={c.category} className={c.passed ? "check pass" : "check fail"}>
            {c.passed ? <CheckIcon /> : <CrossIcon />}
            <span className="check-name">{c.category}</span>
            <span className="check-state">{c.passed ? "pass" : "fail"}</span>
            <span className="check-count">{c.count}</span>
          </li>
        ))}
      </ul>

      <h4 className="paper-label">FINDINGS ({n})</h4>
      <div className="findings">
        {n === 0 ? (
          <p className="paper-empty">No findings. Nothing in this file tripped a rule.</p>
        ) : (
          <ul className="finding-list">
            {shown.map((f, i) => (
              <FindingRow key={`${f.rule_id}-${i}`} finding={f} id={`f-${i}`} />
            ))}
          </ul>
        )}
        {n > shown.length && <p className="paper-empty">{n - shown.length} more not shown.</p>}
      </div>

      <footer className="paper-foot">
        <p className="paper-note">
          {file.suppressed > 0 && <>{file.suppressed} ignored by the ignore file.<br /></>}
          It did not look at tensor weights.
        </p>
        <div className="stamp-slot">
          <div key={`${file.path}-${stampWord}`} className={`stamp ${v}`} role="img" aria-label={`Verdict: ${stampWord}`}>
            <span className="stamp-word">{stampWord}</span>
            <span className="stamp-sub">{n} {n === 1 ? "finding" : "findings"}</span>
          </div>
        </div>
      </footer>
    </article>
  );
}
