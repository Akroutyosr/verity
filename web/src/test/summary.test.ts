import { describe, expect, it } from "vitest";
import answerBreakdownChart from "@contract/api_examples/answer_breakdown_chart.json";
import answerSingle from "@contract/api_examples/answer_single.json";
import answerZeroRows from "@contract/api_examples/answer_zero_rows.json";
import resumeAnswer from "@contract/api_examples/resume_answer.json";
import { EMPTY_ANSWER_FALLBACK, formatRowCount, summaryOf } from "@/lib/summary";

const examples = [
  ["answer_single.json", answerSingle.answer],
  ["answer_breakdown_chart.json", answerBreakdownChart.answer],
  ["answer_zero_rows.json", answerZeroRows.answer],
  ["resume_answer.json", resumeAnswer.answer],
] as const;

describe("summaryOf", () => {
  it.each(examples)("strips table and SQL block from %s", (_name, raw) => {
    const result = summaryOf(raw);
    expect(result.length).toBeGreaterThan(0);
    expect(result).not.toContain("|");
    expect(result).not.toContain("```");
    expect(result).not.toContain("SELECT");
  });

  it("falls back to dataset-neutral copy when answer is empty", () => {
    expect(summaryOf("")).toBe(EMPTY_ANSWER_FALLBACK);
    expect(summaryOf("   \n\n")).toBe(EMPTY_ANSWER_FALLBACK);
    expect(summaryOf(null)).toBe(EMPTY_ANSWER_FALLBACK);
    expect(summaryOf(undefined)).toBe(EMPTY_ANSWER_FALLBACK);
  });

  it("falls back when answer starts with a markdown table or code fence", () => {
    expect(summaryOf("| a | b |\n| --- | --- |\n| 1 | 2 |")).toBe(EMPTY_ANSWER_FALLBACK);
    expect(summaryOf("```sql\nSELECT 1\n```")).toBe(EMPTY_ANSWER_FALLBACK);
  });
});

describe("formatRowCount", () => {
  it("uses singular for 1 row and plural otherwise", () => {
    expect(formatRowCount(0)).toBe("0 rows");
    expect(formatRowCount(1)).toBe("1 row");
    expect(formatRowCount(2)).toBe("2 rows");
  });
});
