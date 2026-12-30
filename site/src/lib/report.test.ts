import { describe, expect, it } from "vitest";
import rules from "../data/rules.json";
import samples from "../data/samples.json";
import {
  type Finding,
  type Rule,
  type Sample,
  checksFor,
  formatBytes,
  parseReport,
  verdict,
} from "./report";

const all = samples.samples as Sample[];
const catalog = rules as Rule[];
const find = (severity: Finding["severity"]): Finding => ({
  rule_id: "HU999",
  severity,
  category: "structure",
  message: "m",
  location: null,
  offset: null,
});

describe("verdict", () => {
  it("is cleared with no findings or only medium and below", () => {
    expect(verdict([])).toBe("cleared");
    expect(verdict([find("medium"), find("low"), find("info")])).toBe(
      "cleared",
    );
  });
  it("is hol-up for high or critical", () => {
    expect(verdict([find("high")])).toBe("hol-up");
    expect(verdict([find("low"), find("critical")])).toBe("hol-up");
  });
});

describe("real samples", () => {
  it("only mention rules in the catalog", () => {
    const ids = new Set(catalog.map((r) => r.id));
    for (const s of all) {
      for (const f of s.report.files[0].findings)
        expect(ids.has(f.rule_id)).toBe(true);
    }
  });
  it("give the expected verdicts", () => {
    const by = Object.fromEntries(
      all.map((s) => [s.id, verdict(s.report.files[0].findings)]),
    );
    expect(by).toEqual({
      clean: "cleared",
      injected: "hol-up",
      gadget: "hol-up",
      malformed: "hol-up",
      overlap: "hol-up",
    });
  });
  it("survive a round trip through the dropped-file parser", () => {
    for (const s of all) {
      const result = parseReport(JSON.stringify(s.report));
      expect(result.ok).toBe(true);
    }
  });
});

describe("checksFor", () => {
  it("lists every catalog category and flags failures", () => {
    const injected = all.find((s) => s.id === "injected")!;
    const checks = checksFor(injected.report.files[0].findings, catalog);
    expect(checks.map((c) => c.category).sort()).toEqual([
      "chat-template",
      "consistency",
      "metadata",
      "payload",
      "runtime",
      "structure",
      "tokenizer",
    ]);
    expect(checks.find((c) => c.category === "chat-template")).toMatchObject({
      count: 1,
      passed: false,
    });
    expect(checks.find((c) => c.category === "structure")?.passed).toBe(true);
  });
  it("shows provenance only when the report has provenance findings", () => {
    const prov: Finding = {
      ...find("low"),
      rule_id: "HU113",
      category: "provenance",
    };
    expect(
      checksFor([], catalog).some((c) => c.category === "provenance"),
    ).toBe(false);
    const checks = checksFor([prov], catalog);
    expect(checks.find((c) => c.category === "provenance")).toMatchObject({
      count: 1,
      passed: false,
    });
  });
  it("shows the store check only when the report has store findings", () => {
    const stored: Finding = {
      ...find("high"),
      rule_id: "HU504",
      category: "store",
    };
    expect(checksFor([], catalog).some((c) => c.category === "store")).toBe(
      false,
    );
    const checks = checksFor([stored], catalog);
    expect(checks.find((c) => c.category === "store")).toMatchObject({
      count: 1,
      passed: false,
    });
  });
  it("shows the intel check only when the report has known-bad findings", () => {
    const intel: Finding = {
      ...find("high"),
      rule_id: "HU802",
      category: "intel",
    };
    expect(checksFor([], catalog).some((c) => c.category === "intel")).toBe(
      false,
    );
    const checks = checksFor([intel], catalog);
    expect(checks.find((c) => c.category === "intel")).toMatchObject({
      count: 1,
      passed: false,
    });
  });
  it("shows the signature check only when the report has signature findings", () => {
    const signature: Finding = {
      ...find("critical"),
      rule_id: "HU813",
      category: "signature",
    };
    expect(checksFor([], catalog).some((c) => c.category === "signature")).toBe(
      false,
    );
    const checks = checksFor([signature], catalog);
    expect(checks.find((c) => c.category === "signature")).toMatchObject({
      count: 1,
      passed: false,
    });
  });
  it("shows the policy check only when the report has policy findings", () => {
    const policy: Finding = {
      ...find("high"),
      rule_id: "HU601",
      category: "policy",
    };
    expect(checksFor([], catalog).some((c) => c.category === "policy")).toBe(
      false,
    );
    const checks = checksFor([policy], catalog);
    expect(checks.find((c) => c.category === "policy")).toMatchObject({
      count: 1,
      passed: false,
    });
  });
});

describe("parseReport", () => {
  it("rejects text that is not JSON", () => {
    expect(parseReport("nope")).toEqual({
      ok: false,
      error: "That file is not JSON.",
    });
  });
  it("rejects JSON from another tool", () => {
    expect(parseReport('{"runs": []}').ok).toBe(false);
    expect(parseReport("[1]").ok).toBe(false);
  });
  it("rejects an empty file list and bad findings", () => {
    expect(parseReport('{"tool":"holup","files":[]}').ok).toBe(false);
    const bad = {
      tool: "holup",
      files: [{ path: "a", size: 1, findings: [{ rule_id: "x" }] }],
    };
    expect(parseReport(JSON.stringify(bad)).ok).toBe(false);
  });
  it("rejects an unknown severity", () => {
    const f = {
      rule_id: "HU1",
      severity: "scary",
      category: "c",
      message: "m",
    };
    const doc = {
      tool: "holup",
      files: [{ path: "a", size: 1, findings: [f] }],
    };
    expect(parseReport(JSON.stringify(doc)).ok).toBe(false);
  });
});

describe("formatBytes", () => {
  it("scales units", () => {
    expect(formatBytes(960)).toBe("960 B");
    expect(formatBytes(2048)).toBe("2.0 KiB");
    expect(formatBytes(5 * 1024 ** 3)).toBe("5.0 GiB");
  });
  it("shows the weights check only when the report has weight findings", () => {
    const weights: Finding = {
      ...find("high"),
      rule_id: "HU332",
      category: "weights",
    };
    expect(checksFor([], catalog).some((c) => c.category === "weights")).toBe(
      false,
    );
    const checks = checksFor([weights], catalog);
    expect(checks.find((c) => c.category === "weights")).toMatchObject({
      count: 1,
      passed: false,
    });
  });
});
