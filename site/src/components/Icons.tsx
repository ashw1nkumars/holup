import type { Severity } from "../lib/report";

const base = {
  width: 16,
  height: 16,
  viewBox: "0 0 16 16",
  fill: "none",
  stroke: "currentColor",
  strokeWidth: 1.5,
  strokeLinecap: "round",
  strokeLinejoin: "round",
  "aria-hidden": true,
  focusable: false,
} as const;

export const CopyIcon = () => (
  <svg {...base}>
    <rect x="5.5" y="5.5" width="8" height="8" rx="1" />
    <path d="M10.5 3.5v-1h-8v8h1" />
  </svg>
);

export const CheckIcon = () => (
  <svg {...base}>
    <path d="m3 8.5 3.2 3.2L13 4.8" />
  </svg>
);

export const CrossIcon = () => (
  <svg {...base}>
    <path d="m4 4 8 8M12 4l-8 8" />
  </svg>
);

export const ChevronIcon = () => (
  <svg {...base} className="chevron">
    <path d="m6 3.5 4.5 4.5L6 12.5" />
  </svg>
);

export const UploadIcon = () => (
  <svg {...base} width={20} height={20} viewBox="0 0 20 20">
    <path d="M10 13V3.5M6 7l4-4 4 4M3.5 13v3h13v-3" />
  </svg>
);

/** Severity as a shape: filled square (critical, high), half square (medium), outline (low), dot (info). */
export function SeverityMark({ severity }: { severity: Severity }) {
  return (
    <svg className={`mark mark-${severity}`} width="12" height="12" viewBox="0 0 12 12" aria-hidden>
      {severity === "info" ? (
        <circle cx="6" cy="6" r="2.5" fill="currentColor" />
      ) : (
        <>
          <rect x="1" y="1" width="10" height="10" fill="none" stroke="currentColor" strokeWidth="1.5" />
          {(severity === "critical" || severity === "high") && (
            <rect x="1" y="1" width="10" height="10" fill="currentColor" />
          )}
          {severity === "medium" && <rect x="1" y="6" width="10" height="5" fill="currentColor" />}
        </>
      )}
    </svg>
  );
}
