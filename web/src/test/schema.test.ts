import { describe, expect, it } from "vitest";
import answerBreakdownChart from "@contract/api_examples/answer_breakdown_chart.json";
import answerSingle from "@contract/api_examples/answer_single.json";
import answerZeroRows from "@contract/api_examples/answer_zero_rows.json";
import dashboardBikeshare from "@contract/api_examples/dashboard_bikeshare.json";
import dashboardLuxuryBroadBased from "@contract/api_examples/dashboard_luxury_broad_based.json";
import dashboardLuxuryUnfiltered from "@contract/api_examples/dashboard_luxury_unfiltered.json";
import errorTimeout from "@contract/api_examples/error_timeout.json";
import metaBikeshare from "@contract/api_examples/meta_bikeshare.json";
import metaLuxury from "@contract/api_examples/meta_luxury.json";
import needsInput from "@contract/api_examples/needs_input.json";
import refusedPii from "@contract/api_examples/refused_pii.json";
import resumeAnswer from "@contract/api_examples/resume_answer.json";
import { apiResponseSchema, isContractVersionMismatch, metaResponseSchema } from "@/lib/api-schema";

const responseExamples = [
  ["answer_breakdown_chart.json", answerBreakdownChart],
  ["answer_single.json", answerSingle],
  ["answer_zero_rows.json", answerZeroRows],
  ["dashboard_bikeshare.json", dashboardBikeshare],
  ["dashboard_luxury_broad_based.json", dashboardLuxuryBroadBased],
  ["dashboard_luxury_unfiltered.json", dashboardLuxuryUnfiltered],
  ["error_timeout.json", errorTimeout],
  ["needs_input.json", needsInput],
  ["refused_pii.json", refusedPii],
  ["resume_answer.json", resumeAnswer],
] as const;

const metaExamples = [
  ["meta_bikeshare.json", metaBikeshare],
  ["meta_luxury.json", metaLuxury],
] as const;

describe("Verity API v1 schemas", () => {
  it.each(responseExamples)("parses %s with apiResponseSchema", (_name, payload) => {
    const result = apiResponseSchema.safeParse(payload);
    expect(result.success).toBe(true);
  });

  it.each(metaExamples)("parses %s with metaResponseSchema", (_name, payload) => {
    const result = metaResponseSchema.safeParse(payload);
    expect(result.success).toBe(true);
  });

  it("preserves unknown extra fields via passthrough()", () => {
    const withExtra = {
      ...answerSingle,
      extra_top_field: "keep-me",
      timings: { ...answerSingle.timings, cache_hit: true },
    };
    const parsed = apiResponseSchema.parse(withExtra) as Record<string, unknown>;
    expect(parsed["extra_top_field"]).toBe("keep-me");
    expect((parsed["timings"] as Record<string, unknown>)["cache_hit"]).toBe(true);

    const metaWithExtra = { ...metaBikeshare, extra_meta: { flag: 1 } };
    const parsedMeta = metaResponseSchema.parse(metaWithExtra) as Record<string, unknown>;
    expect(parsedMeta["extra_meta"]).toEqual({ flag: 1 });
  });

  it("allows up to 7 panels and rejects 0 or 8 panels", () => {
    const basePanel = dashboardBikeshare.spec.panels[0];
    expect(basePanel).toBeDefined();

    const seven = {
      ...dashboardBikeshare,
      spec: {
        ...dashboardBikeshare.spec,
        panels: Array.from({ length: 7 }, (_, i) => ({ ...basePanel, id: i + 1 })),
      },
    };
    expect(apiResponseSchema.safeParse(seven).success).toBe(true);

    const zero = {
      ...dashboardBikeshare,
      spec: { ...dashboardBikeshare.spec, panels: [] },
    };
    expect(apiResponseSchema.safeParse(zero).success).toBe(false);

    const eight = {
      ...dashboardBikeshare,
      spec: {
        ...dashboardBikeshare.spec,
        panels: Array.from({ length: 8 }, (_, i) => ({ ...basePanel, id: i + 1 })),
      },
    };
    expect(apiResponseSchema.safeParse(eight).success).toBe(false);
  });

  it("detects contract_version mismatch without failing parse", () => {
    const mismatched = { ...answerSingle, contract_version: "2" };
    const parsed = apiResponseSchema.parse(mismatched);
    expect(parsed.contract_version).toBe("2");
    expect(isContractVersionMismatch(parsed.contract_version)).toBe(true);
    expect(isContractVersionMismatch("1")).toBe(false);
  });

  it("parses optional summary on answer responses (string, null, or omitted)", () => {
    const withSummary = apiResponseSchema.parse(answerSingle);
    expect(withSummary.status).toBe("answer");
    if (withSummary.status === "answer") {
      expect(withSummary.summary).toBe(answerSingle.summary);
    }

    const withNull = apiResponseSchema.parse({ ...answerSingle, summary: null });
    if (withNull.status === "answer") {
      expect(withNull.summary).toBeNull();
    }

    const { summary: _omitted, ...withoutSummaryPayload } = answerSingle;
    const withoutSummary = apiResponseSchema.parse(withoutSummaryPayload);
    if (withoutSummary.status === "answer") {
      expect(withoutSummary.summary).toBeNull();
    }
  });
});
