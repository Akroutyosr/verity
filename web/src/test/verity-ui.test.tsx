import { QueryClient, QueryClientProvider } from "@tanstack/react-query";
import {
  createMemoryHistory,
  createRootRoute,
  createRoute,
  createRouter,
  RouterProvider,
} from "@tanstack/react-router";
import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import type { ReactNode } from "react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import { AnswerView, Chat } from "@/components/verity/chat";
import { DashboardView } from "@/components/verity/dashboard";
import answerBreakdownChart from "@contract/api_examples/answer_breakdown_chart.json";
import answerSingle from "@contract/api_examples/answer_single.json";
import answerZeroRows from "@contract/api_examples/answer_zero_rows.json";
import dashboardLuxuryBroadBased from "@contract/api_examples/dashboard_luxury_broad_based.json";
import resumeAnswer from "@contract/api_examples/resume_answer.json";
import { apiResponseSchema, type AnswerResponse, type DashboardResponse } from "@/lib/api-schema";
import { clearDashboardStore } from "@/lib/dashboard-store";
import { EMPTY_ANSWER_FALLBACK, summaryOf } from "@/lib/summary";

function renderWithRouter(ui: ReactNode) {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } },
  });
  const rootRoute = createRootRoute({
    component: () => ui,
  });
  const chatRoute = createRoute({
    getParentRoute: () => rootRoute,
    path: "/chat",
    component: () => ui,
  });
  const dashRoute = createRoute({
    getParentRoute: () => rootRoute,
    path: "/dashboard/$id",
    component: () => <div>Dashboard Page</div>,
  });
  const routeTree = rootRoute.addChildren([chatRoute, dashRoute]);
  const router = createRouter({
    routeTree,
    history: createMemoryHistory({ initialEntries: ["/chat"] }),
  });

  return render(
    <QueryClientProvider client={queryClient}>
      <RouterProvider router={router} />
    </QueryClientProvider>,
  );
}

describe("Verity UI components", () => {
  beforeEach(() => {
    clearDashboardStore();
    vi.restoreAllMocks();
    window.HTMLElement.prototype.scrollIntoView = vi.fn();
  });

  it("renders answer, needs_input -> resume, refused, error, and dashboard summary in Chat", async () => {
    renderWithRouter(<Chat />);

    const textarea = await screen.findByLabelText("Ask Verity a question");
    const send = screen.getByLabelText("Send question");

    // Answer
    fireEvent.change(textarea, { target: { value: "How many trips?" } });
    fireEvent.click(send);
    await waitFor(() => expect(screen.getByText("152,988")).toBeInTheDocument());

    // Refused
    fireEvent.change(textarea, { target: { value: "Delete all emails" } });
    fireEvent.click(send);
    await waitFor(() => expect(screen.getByText("Request refused")).toBeInTheDocument());

    // Error with Retry
    fireEvent.change(textarea, { target: { value: "Trigger timeout error" } });
    fireEvent.click(send);
    await waitFor(() => expect(screen.getByText("Something went wrong")).toBeInTheDocument());
    expect(screen.getByRole("button", { name: /Retry/i })).toBeInTheDocument();

    // Needs input -> clicking option resumes
    fireEvent.change(textarea, { target: { value: "Show bike usage" } });
    fireEvent.click(send);
    await waitFor(() =>
      expect(
        screen.getByText("Which metric, time period, and breakdown would you like?"),
      ).toBeInTheDocument(),
    );
    fireEvent.click(screen.getByRole("button", { name: "2025" }));
    await waitFor(() => expect(screen.getAllByText("152,988").length).toBeGreaterThanOrEqual(2));

    // Dashboard summary card with Open full dashboard link
    fireEvent.change(textarea, { target: { value: "Why did net revenue drop in Dubai?" } });
    fireEvent.click(send);
    await waitFor(() => expect(screen.getByText(/Open full dashboard/i)).toBeInTheDocument());
  });

  it("renders API version mismatch banner when contract_version is not 1", async () => {
    vi.stubEnv("VITE_API_URL", "http://localhost:8000");
    vi.spyOn(globalThis, "fetch").mockImplementation((url) => {
      if (String(url).endsWith("/meta")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              contract_version: "1",
              notes: [],
              dataset: "test",
              description: "Test",
              metrics: [],
              dimensions: [],
              example_questions: [],
              capabilities: {},
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            contract_version: "2",
            notes: [],
            status: "answer",
            answer: "Still rendered",
            columns: ["metric"],
            rows: [{ metric: 1 }],
            display_rows: [{ metric: "1" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    });

    renderWithRouter(<Chat />);
    const textarea = await screen.findByLabelText("Ask Verity a question");
    fireEvent.change(textarea, { target: { value: "test mismatch" } });
    fireEvent.click(screen.getByLabelText("Send question"));

    await waitFor(() => expect(screen.getByText(/API version mismatch/i)).toBeInTheDocument());
    expect(screen.getByText("Still rendered")).toBeInTheDocument();
    vi.unstubAllEnvs();
  });

  it("renders DashboardView with a synthetic fx variant panel derived from volume_basket", async () => {
    const parsed = apiResponseSchema.parse(dashboardLuxuryBroadBased) as DashboardResponse;
    const volumePanel = parsed.spec.panels.find((p) => p.variant === "volume_basket");
    expect(volumePanel).toBeDefined();

    // SYNTHETIC FIXTURE: derived from volume_basket panel to verify fx variant rendering
    const syntheticFxPanel = {
      ...volumePanel!,
      id: 7,
      title: "FX vs constant currency (synthetic)",
      variant: "fx" as const,
      display_rows: [{ component: "FX effect (synthetic)", effect: "12,345.00", unit: "EUR" }],
      rows: [{ component: "FX effect (synthetic)", effect: 12345, unit: "EUR" }],
    };

    const entry = {
      id: "synthetic-fx-test",
      contract_version: parsed.contract_version,
      notes: parsed.notes,
      createdAt: new Date().toISOString(),
      spec: {
        ...parsed.spec,
        panels: [...parsed.spec.panels, syntheticFxPanel],
      },
    };

    renderWithRouter(<DashboardView entry={entry} />);

    expect(await screen.findByText(parsed.spec.headline)).toBeInTheDocument();
    expect(screen.getByText("FX vs constant currency (synthetic)")).toBeInTheDocument();
    expect(screen.getByText("fx")).toBeInTheDocument();
    expect(screen.getByText("FX effect (synthetic)")).toBeInTheDocument();
    expect(screen.getByText("12,345.00")).toBeInTheDocument();
    expect(screen.getByText("Key facts")).toBeInTheDocument();
  });

  it("reuses the user message and replaces the failed assistant message on Retry", async () => {
    vi.stubEnv("VITE_API_URL", "http://localhost:8000");
    let askCount = 0;
    vi.spyOn(globalThis, "fetch").mockImplementation((url) => {
      if (String(url).endsWith("/meta")) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              contract_version: "1",
              notes: [],
              dataset: "test",
              description: "Test dataset",
              metrics: [],
              dimensions: [],
              example_questions: [],
              capabilities: {},
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      askCount += 1;
      if (askCount === 1) {
        return Promise.resolve(
          new Response(
            JSON.stringify({
              contract_version: "1",
              notes: [],
              status: "error",
              message: "Temporary failure",
            }),
            { status: 200, headers: { "Content-Type": "application/json" } },
          ),
        );
      }
      return Promise.resolve(
        new Response(
          JSON.stringify({
            contract_version: "1",
            notes: [],
            status: "answer",
            answer:
              "Recovered result.\n\n| trips |\n| --- |\n| 10 |\n\nSQL:\n```sql\nSELECT 10\n```",
            columns: ["trips"],
            rows: [{ trips: 10 }],
            display_rows: [{ trips: "10" }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } },
        ),
      );
    });

    renderWithRouter(<Chat />);
    const textarea = await screen.findByLabelText("Ask Verity a question");
    fireEvent.change(textarea, { target: { value: "Retry this question" } });
    fireEvent.click(screen.getByLabelText("Send question"));

    await waitFor(() => expect(screen.getByText("Temporary failure")).toBeInTheDocument());
    fireEvent.click(screen.getByRole("button", { name: /Retry/i }));

    await waitFor(() => expect(screen.getByText("Recovered result.")).toBeInTheDocument());
    expect(screen.queryByText("Temporary failure")).not.toBeInTheDocument();
    expect(screen.getAllByText("Retry this question")).toHaveLength(1);
    expect(screen.getByText(/1 row\b/)).toBeInTheDocument();
    vi.unstubAllEnvs();
  });

  it.each([
    ["answer_single.json", answerSingle],
    ["answer_breakdown_chart.json", answerBreakdownChart],
    ["answer_zero_rows.json", answerZeroRows],
    ["resume_answer.json", resumeAnswer],
  ])("renders exact API summary for %s when present", (_name, fixture) => {
    const parsed = apiResponseSchema.parse(fixture) as AnswerResponse;
    const { container } = render(<AnswerView response={parsed} />);
    const summaryEl = container.querySelector(".answer-summary");
    expect(summaryEl).not.toBeNull();
    expect(summaryEl?.textContent).toBe(parsed.summary);
  });

  it("prefers response.summary over summaryOf(answer) and falls back when summary is absent", () => {
    const base = apiResponseSchema.parse(answerSingle) as AnswerResponse;

    // 1. Prefers response.summary when present (with rows)
    const withDifferentSummary: AnswerResponse = {
      ...base,
      summary: "Exact API summary sentence.",
      answer: "Different markdown narration.\n\n| trips |\n| --- |\n| 152,988 |",
    };
    const { container, rerender } = render(<AnswerView response={withDifferentSummary} />);
    expect(container.querySelector(".answer-summary")?.textContent).toBe(
      "Exact API summary sentence.",
    );
    expect(screen.queryByText("Different markdown narration.")).not.toBeInTheDocument();

    // 2. Prefers response.summary when display_rows is empty
    rerender(<AnswerView response={{ ...withDifferentSummary, display_rows: [] }} />);
    expect(screen.getByText("Exact API summary sentence.")).toBeInTheDocument();
    expect(screen.queryByText("Different markdown narration.")).not.toBeInTheDocument();

    // 3. Falls back to summaryOf(answer) when summary is null or empty
    rerender(<AnswerView response={{ ...withDifferentSummary, summary: null }} />);
    expect(container.querySelector(".answer-summary")?.textContent).toBe(
      summaryOf(withDifferentSummary.answer),
    );
    expect(screen.getByText("Different markdown narration.")).toBeInTheDocument();

    rerender(<AnswerView response={{ ...withDifferentSummary, summary: "   " }} />);
    expect(container.querySelector(".answer-summary")?.textContent).toBe(
      "Different markdown narration.",
    );

    // 4. Falls back to EMPTY_ANSWER_FALLBACK when both summary is null and answer has no prose
    rerender(
      <AnswerView
        response={{
          ...base,
          summary: null,
          answer: "| trips |\n| --- |\n| 0 |",
          display_rows: [],
        }}
      />,
    );
    expect(screen.getByText(EMPTY_ANSWER_FALLBACK)).toBeInTheDocument();
  });
});
