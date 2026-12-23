import { useMemo, useState } from "react";
import rulesData from "../data/rules.json";
import { SEVERITIES, type Rule, type Severity } from "../lib/report";
import { ChevronIcon, SeverityMark } from "./Icons";

const rules = rulesData as Rule[];
const categories = [...new Set(rules.map((r) => r.category))];
const severities = SEVERITIES.filter((s) => rules.some((r) => r.severity === s));

function RuleRow({ rule }: { rule: Rule }) {
  const [open, setOpen] = useState(false);
  const panel = `rule-${rule.id}`;
  return (
    <li className="rule">
      <button
        type="button"
        className="rule-button"
        aria-expanded={open}
        aria-controls={panel}
        onClick={() => setOpen((v) => !v)}
      >
        <span className="finding-id">{rule.id}</span>
        <span className="finding-sev">
          <SeverityMark severity={rule.severity} />
          {rule.severity}
        </span>
        <span className="rule-title">{rule.title}</span>
        <span className="rule-cat">{rule.category}</span>
        <ChevronIcon />
      </button>
      {open && (
        <p className="rule-detail" id={panel}>
          {rule.rationale}
        </p>
      )}
    </li>
  );
}

export function Rules() {
  const [query, setQuery] = useState("");
  const [category, setCategory] = useState<string | null>(null);
  const [severity, setSeverity] = useState<Severity | null>(null);

  const shown = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rules.filter(
      (r) =>
        (!category || r.category === category) &&
        (!severity || r.severity === severity) &&
        (!q || `${r.id} ${r.title} ${r.rationale}`.toLowerCase().includes(q)),
    );
  }, [query, category, severity]);

  const reset = () => {
    setQuery("");
    setCategory(null);
    setSeverity(null);
  };

  return (
    <section className="section" id="rules" aria-labelledby="rules-title">
      <div className="section-head">
        <h2 id="rules-title">Rules</h2>
        <p>
          Every rule has a stable id, a severity and a written rationale. This list is exported from the
          rule registry.
        </p>
      </div>

      <div className="filters">
        <label className="search">
          <span className="field-label">search</span>
          <input
            type="search"
            value={query}
            placeholder="id, title or words from the rationale"
            onChange={(e) => setQuery(e.target.value)}
          />
        </label>
        <div className="filter-group" role="group" aria-label="Filter by category">
          <span className="field-label">category</span>
          <div className="chips wrap">
            <button type="button" className="chip" aria-pressed={category === null} onClick={() => setCategory(null)}>
              all
            </button>
            {categories.map((c) => (
              <button key={c} type="button" className="chip" aria-pressed={category === c} onClick={() => setCategory(c)}>
                {c}
              </button>
            ))}
          </div>
        </div>
        <div className="filter-group" role="group" aria-label="Filter by severity">
          <span className="field-label">severity</span>
          <div className="chips wrap">
            <button type="button" className="chip" aria-pressed={severity === null} onClick={() => setSeverity(null)}>
              all
            </button>
            {severities.map((s) => (
              <button key={s} type="button" className="chip" aria-pressed={severity === s} onClick={() => setSeverity(s)}>
                <SeverityMark severity={s} />
                {s}
              </button>
            ))}
          </div>
        </div>
      </div>

      <p className="count" aria-live="polite">
        {shown.length} of {rules.length} rules
      </p>
      {shown.length === 0 ? (
        <div className="empty">
          <p>No rule matches those filters.</p>
          <button type="button" className="link-button" onClick={reset}>
            reset filters
          </button>
        </div>
      ) : (
        <ul className="rule-list">
          {shown.map((r) => (
            <RuleRow key={r.id} rule={r} />
          ))}
        </ul>
      )}
    </section>
  );
}
