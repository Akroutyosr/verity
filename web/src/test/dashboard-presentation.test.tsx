import {
  createMemoryHistory,
  createRootRoute,
  createRoute,
  createRouter,
  RouterProvider,
} from "@tanstack/react-router";
import { fireEvent, render, screen, within } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import { DashboardView } from "@/components/verity/dashboard";
import { KpiCards, PanelCard } from "@/components/verity/dashboard-panels";
import { dashboardResponseSchema } from "@/lib/api-schema";
import broad from "@contract/api_examples/dashboard_luxury_broad_based.json";
import luxury from "@contract/api_examples/dashboard_luxury_unfiltered.json";
import bikes from "@contract/api_examples/dashboard_bikeshare.json";

function mount(fixture: unknown) {
  const response = dashboardResponseSchema.parse(fixture);
  const root = createRootRoute({
    component: () => <DashboardView entry={{ id: "test", createdAt: "", ...response }} />,
  });
  const chat = createRoute({ getParentRoute: () => root, path: "/chat" });
  const router = createRouter({
    routeTree: root.addChildren([chat]),
    history: createMemoryHistory({ initialEntries: ["/chat"] }),
  });
  return { response, ...render(<RouterProvider router={router} />) };
}

describe("API dashboard presentation", () => {
  it.each([
    ["broad based", broad],
    ["luxury", luxury],
    ["bikeshare", bikes],
  ])("renders %s in response order with exact KPI strings and receipts", async (_name, fixture) => {
    const { response, container } = mount(fixture);
    await screen.findByRole("heading", { name: response.spec.title });
    expect(Array.from(container.querySelectorAll(".dashboard-panel")).map((el) => el.id)).toEqual(
      response.spec.panels.map((panel) => `panel-${panel.id}`),
    );
    const kpi = response.spec.panels.find((panel) => panel.type === "kpi_row")!;
    const section = screen.getByRole("region", { name: kpi.title });
    for (const row of kpi.display_rows) {
      expect(within(section).getByText(String(row["current"]))).toBeInTheDocument();
      expect(within(section).getByText(String(row["pct_change"]))).toBeInTheDocument();
    }
    const details = section.querySelector(".dashboard-receipts")!;
    fireEvent.click(details.querySelector("summary")!);
    expect(details).toHaveAttribute("open");
    expect(within(details as HTMLElement).getAllByText(kpi.sql).length).toBeGreaterThan(0);
    expect(screen.queryByRole("heading", { name: "Recommendations" })).not.toBeInTheDocument();
    expect(screen.queryByRole("heading", { name: "Insights" })).not.toBeInTheDocument();
  });

  it.each([luxury, bikes])(
    "treats a false premise as information from evidence",
    async (fixture) => {
      const { response, container } = mount(fixture);
      await screen.findByRole("heading", { name: response.spec.title });
      expect(container.querySelector(".dashboard-info")?.textContent).toBe(response.spec.headline);
      expect(screen.queryByRole("alert")).not.toBeInTheDocument();
    },
  );

  it("renders broad-based evidence range and expandable confidence and grouped facts", async () => {
    const { response, container } = mount(broad);
    await screen.findByRole("heading", { name: response.spec.title });
    expect(screen.getByLabelText("Broad-based change")).toHaveTextContent("-74.9% to -35.7%");
    const confidence = container.querySelector(".dashboard-confidence")!;
    fireEvent.click(confidence.querySelector("summary")!);
    expect(confidence).toHaveAttribute("open");
    expect(confidence.textContent).toContain(response.spec.confidence_reasons[0]);
    const facts = container.querySelector(".dashboard-facts")!;
    fireEvent.click(facts.querySelector("summary")!);
    expect(facts).toHaveAttribute("open");
    expect(
      within(facts as HTMLElement).getByRole("heading", { name: "driver dispersion" }),
    ).toBeInTheDocument();
  });

  it("uses the same signed renderer for a synthetic fx fixture without computing a total", () => {
    const panel = dashboardResponseSchema
      .parse(broad)
      .spec.panels.find((panel) => panel.variant === "volume_basket")!;
    const synthetic = {
      ...panel,
      id: 7,
      variant: "fx" as const,
      title: "Synthetic FX",
      rows: [{ component: "FX effect", effect: 12345, unit: "EUR" }],
      display_rows: [{ component: "FX effect", effect: "12,345.00", unit: "EUR" }],
      columns: ["component", "effect", "unit"],
    };
    const { container } = render(<PanelCard panel={synthetic} />);
    expect(screen.getByRole("img", { name: "Synthetic FX chart" })).toBeInTheDocument();
    expect(screen.getByText("12,345.00")).toBeInTheDocument();
    expect(container.textContent).not.toContain("Total change");
  });

  it("shows failed panel errors without a chart, even with populated rows", () => {
    const panel = dashboardResponseSchema
      .parse(bikes)
      .spec.panels.find((panel) => panel.type === "line")!;
    render(<PanelCard panel={{ ...panel, status: "failed", error: "Query unavailable" }} />);
    expect(screen.getByRole("status")).toHaveTextContent("Query unavailable");
    expect(screen.queryByRole("img")).not.toBeInTheDocument();
  });

  it("limits compact summaries to four exact deltas and never uses raw values as display text", () => {
    const panel = dashboardResponseSchema.parse(bikes).spec.panels[0]!;
    const { container } = render(
      <KpiCards
        panel={{
          ...panel,
          display_rows: Array.from({ length: 5 }, (_, i) => ({
            label: `Metric ${i}`,
            abs_change: `Exact ${i}`,
            pct_change: "+6.4%",
          })),
        }}
        compact
      />,
    );
    expect(container.querySelectorAll(".dashboard-kpi")).toHaveLength(4);
    expect(screen.getByText("Exact 3")).toBeInTheDocument();
    expect(screen.queryByText("Exact 4")).not.toBeInTheDocument();
  });
});
