export const EMPTY_ANSWER_FALLBACK = "Here is the result.";

/**
 * Extracts only the summary text from an API `answer` markdown string:
 * takes the content before the first blank line, strips any accidental
 * markdown table or code fence lines, and trims it.
 */
export function summaryOf(answer: string | null | undefined): string {
  if (!answer) return EMPTY_ANSWER_FALLBACK;
  const normalized = answer.replace(/\r\n/g, "\n");
  const beforeBlankLine = normalized.split(/\n\s*\n/, 1)[0] ?? "";
  const trimmed = beforeBlankLine.trim();

  if (!trimmed || trimmed.includes("```") || trimmed.startsWith("|")) {
    return EMPTY_ANSWER_FALLBACK;
  }

  return trimmed;
}

export function formatRowCount(count: number): string {
  return `${count} ${count === 1 ? "row" : "rows"}`;
}
