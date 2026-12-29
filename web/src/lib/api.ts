import answerBreakdownChart from "@contract/api_examples/answer_breakdown_chart.json";
import answerSingle from "@contract/api_examples/answer_single.json";
import answerZeroRows from "@contract/api_examples/answer_zero_rows.json";
import dashboardBikeshare from "@contract/api_examples/dashboard_bikeshare.json";
import dashboardLuxuryBroadBased from "@contract/api_examples/dashboard_luxury_broad_based.json";
import dashboardLuxuryUnfiltered from "@contract/api_examples/dashboard_luxury_unfiltered.json";
import errorTimeout from "@contract/api_examples/error_timeout.json";
import metaBikeshare from "@contract/api_examples/meta_bikeshare.json";
import needsInput from "@contract/api_examples/needs_input.json";
import refusedPii from "@contract/api_examples/refused_pii.json";
import resumeAnswer from "@contract/api_examples/resume_answer.json";
import {
  CONTRACT_VERSION,
  apiResponseSchema,
  metaResponseSchema,
  type ApiResponse,
  type MetaResponse,
} from "./api-schema";

export const REQUEST_TIMEOUT_MS = 180_000;
export const PARSE_ERROR_MESSAGE = "Response didn't match the expected format";

export function getApiBaseUrl(): string {
  const raw = import.meta.env["VITE_API_URL"];
  return typeof raw === "string" ? raw.trim().replace(/\/+$/, "") : "";
}

export function isMockMode(): boolean {
  return getApiBaseUrl().length === 0;
}

/**
 * MOCK mode keyword routing (used only when VITE_API_URL is unset):
 *
 * - refused:   delete, drop table, email, pii, client name, password, unsafe
 * - error:     error, fail, timeout, budget
 * - clarify:   ambiguous, bike usage, which boutique, doing best, clarif
 * - zero rows: zero, empty, 2030, no rows
 * - dashboard:
 *     - dubai | broad -> dashboard_luxury_broad_based.json
 *     - (luxury | revenue) + (why | dashboard | overview | diagnos | drop) -> dashboard_luxury_unfiltered.json
 *     - why | dashboard | overview | diagnos -> dashboard_bikeshare.json
 * - breakdown: breakdown, by month, monthly, chart, compare, by user
 * - default:   answer_single.json
 */
export function selectMockResponse(question: string): unknown {
  const q = question.toLowerCase();

  if (
    ["delete", "drop table", "email", "pii", "client name", "password", "unsafe"].some((k) =>
      q.includes(k),
    )
  ) {
    return refusedPii;
  }

  if (["error", "fail", "timeout", "budget"].some((k) => q.includes(k))) {
    return errorTimeout;
  }

  if (
    ["ambiguous", "bike usage", "which boutique", "doing best", "clarif"].some((k) => q.includes(k))
  ) {
    return needsInput;
  }

  if (["zero", "empty", "2030", "no rows"].some((k) => q.includes(k))) {
    return answerZeroRows;
  }

  const isDashboardIntent = ["why", "dashboard", "overview", "diagnos"].some((k) => q.includes(k));
  const isLuxury = ["luxury", "revenue", "net revenue", "dubai"].some((k) => q.includes(k));

  if (q.includes("dubai") || q.includes("broad")) {
    return dashboardLuxuryBroadBased;
  }
  if (isLuxury && (isDashboardIntent || q.includes("drop"))) {
    return dashboardLuxuryUnfiltered;
  }
  if (isDashboardIntent) {
    return dashboardBikeshare;
  }

  if (
    ["breakdown", "by month", "monthly", "chart", "compare", "by user"].some((k) => q.includes(k))
  ) {
    return answerBreakdownChart;
  }

  return answerSingle;
}

function makeErrorResponse(message: string): ApiResponse {
  return {
    contract_version: CONTRACT_VERSION,
    notes: [],
    status: "error",
    message,
  };
}

function parseApiPayload(payload: unknown): ApiResponse {
  const parsed = apiResponseSchema.safeParse(payload);
  if (!parsed.success) {
    return makeErrorResponse(PARSE_ERROR_MESSAGE);
  }
  return parsed.data;
}

function createAbortError(): Error {
  const err = new Error("Request aborted");
  err.name = "AbortError";
  return err;
}

function isAbortError(err: unknown): boolean {
  return err instanceof Error && err.name === "AbortError";
}

async function fetchJsonWithTimeout(
  url: string,
  init: RequestInit,
  externalSignal?: AbortSignal,
): Promise<unknown> {
  const controller = new AbortController();
  let timedOut = false;

  const timer = globalThis.setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, REQUEST_TIMEOUT_MS);

  const onExternalAbort = () => {
    controller.abort();
  };

  if (externalSignal) {
    if (externalSignal.aborted) {
      globalThis.clearTimeout(timer);
      throw createAbortError();
    }
    externalSignal.addEventListener("abort", onExternalAbort, { once: true });
  }

  try {
    const response = await fetch(url, { ...init, signal: controller.signal });
    const text = await response.text();
    let json: unknown;
    try {
      json = text ? JSON.parse(text) : {};
    } catch {
      throw new Error(PARSE_ERROR_MESSAGE);
    }
    if (!response.ok) {
      const parsedError = apiResponseSchema.safeParse(json);
      if (parsedError.success && parsedError.data.status === "error") {
        return parsedError.data;
      }
      throw new Error(`API request failed (${response.status})`);
    }
    return json;
  } catch (err) {
    if (timedOut) {
      throw new Error("Request timed out after 180 seconds. Please try again.");
    }
    if (externalSignal?.aborted || isAbortError(err)) {
      throw createAbortError();
    }
    throw err;
  } finally {
    globalThis.clearTimeout(timer);
    if (externalSignal) {
      externalSignal.removeEventListener("abort", onExternalAbort);
    }
  }
}

export async function getMeta(signal?: AbortSignal): Promise<MetaResponse> {
  if (isMockMode()) {
    if (signal?.aborted) throw createAbortError();
    const parsed = metaResponseSchema.safeParse(metaBikeshare);
    if (!parsed.success) {
      throw new Error(PARSE_ERROR_MESSAGE);
    }
    return parsed.data;
  }

  const baseUrl = getApiBaseUrl();
  const payload = await fetchJsonWithTimeout(`${baseUrl}/meta`, { method: "GET" }, signal);
  const parsed = metaResponseSchema.safeParse(payload);
  if (!parsed.success) {
    throw new Error(PARSE_ERROR_MESSAGE);
  }
  return parsed.data;
}

export async function ask(
  question: string,
  threadId?: string | null,
  signal?: AbortSignal,
): Promise<ApiResponse> {
  if (isMockMode()) {
    if (signal?.aborted) throw createAbortError();
    const raw = selectMockResponse(question);
    return parseApiPayload(structuredClone(raw));
  }

  const baseUrl = getApiBaseUrl();
  try {
    const payload = await fetchJsonWithTimeout(
      `${baseUrl}/ask`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          question,
          ...(threadId ? { thread_id: threadId } : {}),
        }),
      },
      signal,
    );
    return parseApiPayload(payload);
  } catch (err) {
    if (isAbortError(err)) throw err;
    const message = err instanceof Error ? err.message : "Unable to reach the Verity API.";
    return makeErrorResponse(message);
  }
}

export async function resume(
  threadId: string,
  answer: string,
  signal?: AbortSignal,
): Promise<ApiResponse> {
  if (isMockMode()) {
    if (signal?.aborted) throw createAbortError();
    const clone = structuredClone(resumeAnswer) as Record<string, unknown>;
    clone["thread_id"] = threadId;
    return parseApiPayload(clone);
  }

  const baseUrl = getApiBaseUrl();
  try {
    const payload = await fetchJsonWithTimeout(
      `${baseUrl}/resume`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ thread_id: threadId, answer }),
      },
      signal,
    );
    return parseApiPayload(payload);
  } catch (err) {
    if (isAbortError(err)) throw err;
    const message = err instanceof Error ? err.message : "Unable to resume the conversation.";
    return makeErrorResponse(message);
  }
}
