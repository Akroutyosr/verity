import { z } from "zod";

export const CONTRACT_VERSION = "1";
export const MAX_PANELS = 7;

const jsonRecordSchema = z.record(z.string(), z.unknown());

export const timingsSchema = z
  .object({
    total_ms: z.number(),
    llm_ms: z.number(),
  })
  .passthrough();

export const receiptsSchema = z
  .object({
    sql: z.string().nullable().default(null),
    executed_sql: z.string().nullable().default(null),
    row_cap: z.number().int().nullable().default(null),
    repairs: z.array(z.unknown()).default([]),
  })
  .passthrough();

export const factItemSchema = z
  .object({
    id: z.string(),
    label: z.string(),
    value: z.unknown().default(null),
    unit: z.string().default(""),
    direction: z.enum(["up", "down", "flat"]).default("flat"),
    evidence: jsonRecordSchema.default({}),
  })
  .passthrough();

export const analysisPayloadSchema = z
  .object({
    facts: z.array(factItemSchema).default([]),
    charts: z.array(jsonRecordSchema).default([]),
    notes: z.array(z.string()).default([]),
    tools: z.array(z.string()).default([]),
  })
  .passthrough();

export const chartComparisonSchema = z
  .object({
    label: z.string().default(""),
    boundary_date: z.string().nullable().default(null),
  })
  .passthrough();

export const chartSpecSchema = z
  .object({
    kind: z.enum(["line", "bar", "waterfall", "table", "none"]).default("none"),
    x: z.string().nullable().default(null),
    y: z.array(z.string()).default([]),
    series: z.array(z.string()).default([]),
    comparison: chartComparisonSchema.nullable().default(null),
    unit: z.string().default(""),
  })
  .passthrough();

export const panelTypeSchema = z.enum([
  "kpi_row",
  "line",
  "bar",
  "waterfall",
  "histogram",
  "scatter",
  "table",
  "delta_table",
]);

export const panelVariantSchema = z.enum(["volume_basket", "fx"]).nullable().default(null);

export const apiPanelSchema = z
  .object({
    id: z.number().int(),
    type: panelTypeSchema,
    variant: panelVariantSchema,
    title: z.string(),
    takeaway: z.string().default(""),
    metrics: z.array(z.string()).default([]),
    metric: z.string().nullable().default(null),
    by: z.string().nullable().default(null),
    unit: z.string().default(""),
    chart: chartSpecSchema.nullable().default(null),
    columns: z.array(z.string()).default([]),
    rows: z.array(jsonRecordSchema).default([]),
    display_rows: z.array(jsonRecordSchema).default([]),
    sql: z.string().default(""),
    executed_sql: z.string().default(""),
    status: z.enum(["ok", "failed"]).default("ok"),
    error: z.string().nullable().default(null),
    windows: z.array(jsonRecordSchema).default([]),
    boundary_date: z.string().nullable().default(null),
    boundary: jsonRecordSchema.nullable().default(null),
  })
  .passthrough();

export const insightSchema = z
  .object({
    text: z.string(),
    evidence_panel_ids: z.array(z.number().int()).min(1),
    confidence: z.enum(["low", "medium", "high"]),
  })
  .passthrough();

export const recommendationSchema = z
  .object({
    action: z.string(),
    impact: z.string(),
    caveat: z.string(),
    evidence_panel_ids: z.array(z.number().int()).min(1),
  })
  .passthrough();

export const dashboardSpecSchema = z
  .object({
    title: z.string(),
    headline: z.string(),
    confidence: z.enum(["low", "medium", "high"]).default("medium"),
    confidence_reasons: z.array(z.string()).default([]),
    panels: z.array(apiPanelSchema).min(1).max(MAX_PANELS),
    facts: z.array(factItemSchema).default([]),
    filters: z.array(jsonRecordSchema).default([]),
    notes: z.array(z.string()).default([]),
    insights: z.array(insightSchema).default([]),
    recommendations: z.array(recommendationSchema).default([]),
  })
  .passthrough();

const baseResponseFields = {
  // Accept any string so mismatched versions can still render with a warning banner.
  contract_version: z.string().default(CONTRACT_VERSION),
  notes: z.array(z.string()).default([]),
};

export const answerResponseSchema = z
  .object({
    ...baseResponseFields,
    status: z.literal("answer"),
    answer: z.string().default(""),
    summary: z.string().nullable().default(null),
    sql: z.string().nullable().default(null),
    executed_sql: z.string().nullable().default(null),
    row_cap: z.number().int().nullable().default(null),
    repairs: z.array(z.unknown()).default([]),
    sql_path: z.string().nullable().default(null),
    rows: z.array(jsonRecordSchema).default([]),
    display_rows: z.array(jsonRecordSchema).default([]),
    columns: z.array(z.string()).default([]),
    facts: z.array(factItemSchema).default([]),
    analysis: analysisPayloadSchema.optional(),
    receipts: receiptsSchema.optional(),
    thread_id: z.string().nullable().default(null),
    timings: timingsSchema.nullable().default(null),
  })
  .passthrough();

export const needsInputResponseSchema = z
  .object({
    ...baseResponseFields,
    status: z.literal("needs_input"),
    question: z.string(),
    options: z.array(z.string()).default([]),
    kind: z.string().default("clarify"),
    thread_id: z.string().nullable().default(null),
  })
  .passthrough();

export const refusedResponseSchema = z
  .object({
    ...baseResponseFields,
    status: z.literal("refused"),
    reason: z.string(),
  })
  .passthrough();

export const errorResponseSchema = z
  .object({
    ...baseResponseFields,
    status: z.literal("error"),
    message: z.string(),
  })
  .passthrough();

export const dashboardResponseSchema = z
  .object({
    ...baseResponseFields,
    status: z.literal("dashboard"),
    spec: dashboardSpecSchema,
    thread_id: z.string().nullable().default(null),
    timings: timingsSchema.nullable().default(null),
  })
  .passthrough();

export const apiResponseSchema = z.discriminatedUnion("status", [
  answerResponseSchema,
  needsInputResponseSchema,
  refusedResponseSchema,
  errorResponseSchema,
  dashboardResponseSchema,
]);

export const metaMetricSchema = z
  .object({
    name: z.string(),
    label: z.string(),
    description: z.string().default(""),
    unit: z.string().default(""),
    currency: z.string().nullable().default(null),
  })
  .passthrough();

export const metaDimensionSchema = z
  .object({
    name: z.string(),
    label: z.string(),
  })
  .passthrough();

export const capabilitiesSchema = z
  .object({
    rerun: z.boolean().default(false),
    pin: z.boolean().default(false),
    export: z.boolean().default(false),
    share: z.boolean().default(false),
    saved_dashboards: z.boolean().default(false),
    streaming_progress: z.boolean().default(false),
  })
  .passthrough();

export const metaResponseSchema = z
  .object({
    ...baseResponseFields,
    dataset: z.string(),
    description: z.string().default(""),
    metrics: z.array(metaMetricSchema).default([]),
    dimensions: z.array(metaDimensionSchema).default([]),
    example_questions: z.array(z.string()).default([]),
    capabilities: capabilitiesSchema.default({
      rerun: false,
      pin: false,
      export: false,
      share: false,
      saved_dashboards: false,
      streaming_progress: false,
    }),
  })
  .passthrough();

export type Timings = z.infer<typeof timingsSchema>;
export type Receipts = z.infer<typeof receiptsSchema>;
export type FactItem = z.infer<typeof factItemSchema>;
export type AnalysisPayload = z.infer<typeof analysisPayloadSchema>;
export type ChartSpec = z.infer<typeof chartSpecSchema>;
export type ApiPanel = z.infer<typeof apiPanelSchema>;
export type DashboardSpec = z.infer<typeof dashboardSpecSchema>;
export type AnswerResponse = z.infer<typeof answerResponseSchema>;
export type NeedsInputResponse = z.infer<typeof needsInputResponseSchema>;
export type RefusedResponse = z.infer<typeof refusedResponseSchema>;
export type ErrorResponse = z.infer<typeof errorResponseSchema>;
export type DashboardResponse = z.infer<typeof dashboardResponseSchema>;
export type ApiResponse = z.infer<typeof apiResponseSchema>;
export type MetaResponse = z.infer<typeof metaResponseSchema>;
export type Capabilities = z.infer<typeof capabilitiesSchema>;

export function isContractVersionMismatch(version?: string | null): boolean {
  return Boolean(version && version !== CONTRACT_VERSION);
}
