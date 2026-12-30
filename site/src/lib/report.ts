export const SEVERITIES = [
  "critical",
  "high",
  "medium",
  "low",
  "info",
] as const;
export type Severity = (typeof SEVERITIES)[number];

export interface Finding {
  rule_id: string;
  severity: Severity;
  category: string;
  message: string;
  location: string | null;
  offset: number | null;
}

export interface FileReport {
  path: string;
  size: number;
  gguf_version: number | null;
  findings: Finding[];
  suppressed: number;
}

export interface ScanDocument {
  tool: "holup";
  version: string;
  files: FileReport[];
}

export interface Rule {
  id: string;
  severity: Severity;
  category: string;
  title: string;
  rationale: string;
}

export interface Sample {
  id: string;
  label: string;
  blurb: string;
  tensors: number;
  keys: number;
  report: ScanDocument;
}

export type Verdict = "hol-up" | "cleared";

export function verdict(findings: Finding[]): Verdict {
  return findings.some(
    (f) => f.severity === "high" || f.severity === "critical",
  )
    ? "hol-up"
    : "cleared";
}

export function verdictLabel(v: Verdict): string {
  return v === "hol-up" ? "HOL UP" : "CLEARED";
}

export interface CategoryCheck {
  category: string;
  count: number;
  passed: boolean;
}

/** Categories whose rules run only on request, so a report without findings says nothing. */
const OPT_IN_CATEGORIES = new Set([
  "provenance",
  "store",
  "policy",
  "intel",
  "signature",
  "weights",
]);

/**
 * One row per rule category in the catalog, plus any category only the report mentions.
 * An opt-in category (provenance needs `--online`, store runs only for Ollama targets, policy
 * runs only when a policy file exists, intel needs a known-bad list, signature needs a model.sig
 * beside the file, weights needs `scan --weights`) is listed only when the report has findings for it, because a pass would
 * claim a check that may never have run.
 */
export function checksFor(findings: Finding[], rules: Rule[]): CategoryCheck[] {
  const seen = new Set(findings.map((f) => f.category));
  const categories = [
    ...new Set([...rules.map((r) => r.category), ...seen]),
  ].filter(
    (category) => !OPT_IN_CATEGORIES.has(category) || seen.has(category),
  );
  return categories.map((category) => {
    const count = findings.filter((f) => f.category === category).length;
    return { category, count, passed: count === 0 };
  });
}

export function formatBytes(n: number): string {
  if (n < 1024) return `${n} B`;
  const units = ["KiB", "MiB", "GiB", "TiB"];
  let value = n / 1024;
  let i = 0;
  while (value >= 1024 && i < units.length - 1) {
    value /= 1024;
    i += 1;
  }
  return `${value >= 100 ? value.toFixed(0) : value.toFixed(1)} ${units[i]}`;
}

export function formatCount(n: number): string {
  return n.toLocaleString("en-US");
}

export type ParseResult =
  { ok: true; doc: ScanDocument } | { ok: false; error: string };

export const MAX_REPORT_BYTES = 8 * 1024 * 1024;

const isRecord = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

function parseFinding(v: unknown): Finding | null {
  if (!isRecord(v)) return null;
  const { rule_id, severity, category, message, location, offset } = v;
  if (typeof rule_id !== "string" || typeof message !== "string") return null;
  if (typeof category !== "string") return null;
  if (!SEVERITIES.includes(severity as Severity)) return null;
  if (
    location !== null &&
    location !== undefined &&
    typeof location !== "string"
  )
    return null;
  if (offset !== null && offset !== undefined && typeof offset !== "number")
    return null;
  return {
    rule_id,
    severity: severity as Severity,
    category,
    message,
    location: (location as string | null | undefined) ?? null,
    offset: (offset as number | null | undefined) ?? null,
  };
}

function parseFile(v: unknown): FileReport | null {
  if (!isRecord(v)) return null;
  const { path, size, gguf_version, findings, suppressed } = v;
  if (
    typeof path !== "string" ||
    typeof size !== "number" ||
    !Array.isArray(findings)
  )
    return null;
  if (
    gguf_version !== null &&
    gguf_version !== undefined &&
    typeof gguf_version !== "number"
  ) {
    return null;
  }
  const parsed = findings.map(parseFinding);
  if (parsed.some((f) => f === null)) return null;
  return {
    path,
    size,
    gguf_version: (gguf_version as number | null | undefined) ?? null,
    findings: parsed as Finding[],
    suppressed: typeof suppressed === "number" ? suppressed : 0,
  };
}

/** Validate the output of `holup scan --format json`. Never throws. */
export function parseReport(text: string): ParseResult {
  let raw: unknown;
  try {
    raw = JSON.parse(text);
  } catch {
    return { ok: false, error: "That file is not JSON." };
  }
  return parseReportValue(raw);
}

/** Validate an already parsed report document. Never throws. */
export function parseReportValue(raw: unknown): ParseResult {
  if (!isRecord(raw) || raw.tool !== "holup" || !Array.isArray(raw.files)) {
    return {
      ok: false,
      error: "That JSON is not the output of holup scan --format json.",
    };
  }
  if (raw.files.length === 0) {
    return { ok: false, error: "The report lists no files." };
  }
  const files = raw.files.map(parseFile);
  if (files.some((f) => f === null)) {
    return {
      ok: false,
      error: "The report has a file or finding in an unexpected shape.",
    };
  }
  return {
    ok: true,
    doc: {
      tool: "holup",
      version: typeof raw.version === "string" ? raw.version : "unknown",
      files: files as FileReport[],
    },
  };
}

export function baseName(path: string): string {
  const parts = path.split(/[\\/]/);
  return parts[parts.length - 1] || path;
}
