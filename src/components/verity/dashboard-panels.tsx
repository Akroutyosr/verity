import {
  ArrowDownRight,
  ArrowUpRight,
  ChevronDown,
  FileCode2,
  Info,
  Minus,
  ShieldCheck,
} from "lucide-react";
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  Line,
  LineChart,
  ReferenceArea,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import type { ApiPanel, DashboardSpec } from "@/lib/api-schema";
import { formatCellValue } from "./evidence";

const COLORS = ["var(--chart-1)", "var(--chart-2)", "var(--chart-3)", "var(--chart-4)"];

export function ConfidenceBadge({ spec }: { spec: DashboardSpec }) {
  return (
    <details className={`dashboard-confidence confidence-${spec.confidence}`}>
      <summary>
        <ShieldCheck size={14} /> {spec.confidence} confidence <ChevronDown size={13} />
      </summary>
      {spec.confidence_reasons.length > 0 && (
        <ul>
          {spec.confidence_reasons.map((reason, i) => (
            <li key={i}>{reason}</li>
          ))}
        </ul>
      )}
    </details>
  );
}

function signClass(value: unknown) {
  const text = formatCellValue(value).trim();
  if (text.startsWith("-")) return "delta-negative";
  if (/[1-9]/.test(text)) return "delta-positive";
  return "delta-neutral";
}

export function KpiCards({ panel, compact = false }: { panel: ApiPanel; compact?: boolean }) {
  const rows = compact ? panel.display_rows.slice(0, 4) : panel.display_rows;
  return (
    <div className={`dashboard-kpis${compact ? " compact" : ""}`}>
      {rows.map((row, i) => {
        const change = row["abs_change"] ?? row["change"];
        const pct = row["pct_change"] ?? row["change_pct"];
        const tone = signClass(pct ?? change);
        const Arrow =
          tone === "delta-negative"
            ? ArrowDownRight
            : tone === "delta-positive"
              ? ArrowUpRight
              : Minus;
        return (
          <article className="dashboard-kpi" key={i}>
            <div className="dashboard-kpi-label">
              {formatCellValue(row["label"] ?? row["metric"])}
              <span>{formatCellValue(row["unit"] ?? panel.unit)}</span>
            </div>
            {!compact && (
              <>
                <strong className="dashboard-kpi-value">{formatCellValue(row["current"])}</strong>
                {row["previous"] != null && (
                  <p className="dashboard-kpi-previous">
                    Previous <span>{formatCellValue(row["previous"])}</span>
                  </p>
                )}
              </>
            )}
            <div className={`dashboard-kpi-change ${tone}`}>
              <Arrow size={16} aria-hidden="true" />
              <span>{formatCellValue(change)}</span>
              <strong>{formatCellValue(pct)}</strong>
            </div>
          </article>
        );
      })}
    </div>
  );
}

export function PanelTable({ panel }: { panel: ApiPanel }) {
  const columns = panel.columns.length ? panel.columns : Object.keys(panel.display_rows[0] ?? {});
  const delta = panel.type === "delta_table";
  const max = delta
    ? Math.max(1, ...panel.rows.map((row) => Math.abs(Number(row["change"]) || 0)))
    : 1;
  return (
    <div
      className="dashboard-table-scroll"
      tabIndex={0}
      role="region"
      aria-label={`${panel.title} data`}
    >
      <table className="dashboard-table" aria-label={panel.title}>
        <thead>
          <tr>
            {columns.map((col) => (
              <th key={col} scope="col">
                {col.replaceAll("_", " ")}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {panel.display_rows.map((row, i) => (
            <tr key={i}>
              {columns.map((col) => {
                const value = formatCellValue(row[col]);
                const signed = [
                  "change",
                  "change_pct",
                  "abs_change",
                  "pct_change",
                  "effect",
                ].includes(col);
                const numeric =
                  typeof panel.rows[i]?.[col] === "number" || /^[+-]?[\d,.]+%?$/.test(value);
                return (
                  <td
                    key={col}
                    className={`${numeric ? "numeric" : ""} ${signed ? signClass(value) : ""}`}
                  >
                    {delta && col === "change" ? (
                      <span className="dashboard-inline-change">
                        <span>{value}</span>
                        <i
                          aria-hidden="true"
                          style={{
                            width: `${(Math.abs(Number(panel.rows[i]?.["change"]) || 0) / max) * 52}px`,
                          }}
                        />
                      </span>
                    ) : (
                      value
                    )}
                  </td>
                );
              })}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function ChartTooltip({
  active,
  payload,
  panel,
}: {
  active?: boolean;
  payload?: ReadonlyArray<{ payload?: Record<string, unknown> }>;
  panel: ApiPanel;
}) {
  if (!active || !payload?.length) return null;
  const index = Number(payload[0]?.payload?.["__index"]);
  const display = panel.display_rows[index];
  if (!display) return null;
  return (
    <div className="dashboard-chart-tooltip">
      {Object.entries(display).map(([key, value]) => (
        <div key={key}>
          <span>{key.replaceAll("_", " ")}</span>
          <strong>
            {formatCellValue(value)}
            {typeof panel.rows[index]?.[key] === "number" && panel.unit && !key.includes("pct")
              ? ` ${panel.unit}`
              : ""}
          </strong>
        </div>
      ))}
    </div>
  );
}

function axisValue(value: unknown, unit: string) {
  const formatted =
    typeof value === "number"
      ? new Intl.NumberFormat("en", { maximumFractionDigits: 2 }).format(value)
      : formatCellValue(value);
  return unit ? `${formatted} ${unit}` : formatted;
}

function PanelChart({ panel, waterfall = false }: { panel: ApiPanel; waterfall?: boolean }) {
  const x = waterfall
    ? panel.variant
      ? "component"
      : (panel.chart?.x ?? "segment")
    : panel.chart?.x;
  const ys = waterfall ? [panel.variant ? "effect" : "change"] : (panel.chart?.y ?? []);
  if (!x || !ys.length || !panel.rows.length) return <PanelTable panel={panel} />;
  const data: Record<string, unknown>[] = panel.rows.map((row, i) => ({ ...row, __index: i }));
  const boundary = panel.chart?.comparison?.boundary_date ?? panel.boundary_date;
  const comparison = panel.windows.find((window) => window["role"] === "comparison");
  const current = panel.windows.find((window) => window["role"] === "current");
  const boundaryLabel = [comparison?.["label"], current?.["label"]]
    .filter(Boolean)
    .map(formatCellValue)
    .join(" → ");
  return (
    <>
      {!waterfall && boundaryLabel && (
        <div className="dashboard-windows">
          <span>{formatCellValue(comparison?.["label"])}</span>
          <span>{formatCellValue(current?.["label"])}</span>
        </div>
      )}
      <div
        className={`dashboard-chart${waterfall ? " signed-chart" : ""}`}
        role="img"
        aria-label={`${panel.title} chart`}
        tabIndex={0}
      >
        <ResponsiveContainer width="100%" height="100%">
          {waterfall ? (
            <BarChart
              data={data}
              layout="vertical"
              margin={{ top: 8, right: 12, left: 0, bottom: 8 }}
              accessibilityLayer
            >
              <CartesianGrid horizontal={false} stroke="var(--border)" strokeDasharray="3 5" />
              <XAxis
                type="number"
                tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                tickFormatter={(value) => axisValue(value, panel.unit)}
                tickLine={false}
                axisLine={false}
              />
              <YAxis
                type="category"
                dataKey={x}
                width={125}
                tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                tickLine={false}
                axisLine={false}
              />
              <ReferenceLine x={0} stroke="var(--border)" />
              <Tooltip cursor={{ fill: "var(--muted)" }} content={<ChartTooltip panel={panel} />} />
              <Bar
                dataKey={ys[0] ?? "change"}
                radius={[4, 4, 4, 4]}
                maxBarSize={22}
                isAnimationActive={false}
              >
                {data.map((row, i) => (
                  <Cell
                    key={i}
                    fill={Number(row[ys[0] ?? "change"]) < 0 ? "var(--negative)" : "var(--chart-1)"}
                  />
                ))}
              </Bar>
            </BarChart>
          ) : (
            <LineChart
              data={data}
              margin={{ top: 25, right: 20, left: 5, bottom: 8 }}
              accessibilityLayer
            >
              <CartesianGrid vertical={false} strokeDasharray="3 5" stroke="var(--border)" />
              <XAxis
                dataKey={x}
                tickFormatter={(value) =>
                  formatCellValue(panel.display_rows.find((row) => row[x] === value)?.[x] ?? value)
                }
                tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                minTickGap={45}
                tickLine={false}
                axisLine={false}
              />
              <YAxis
                width={85}
                tick={{ fontSize: 10, fill: "var(--muted-foreground)" }}
                tickFormatter={(value) => axisValue(value, panel.unit)}
                tickLine={false}
                axisLine={false}
              />
              {boundary && (
                <ReferenceArea
                  x1={formatCellValue(data[0]?.[x])}
                  x2={boundary}
                  fill="var(--chart-3)"
                  fillOpacity={0.12}
                />
              )}
              {boundary && (
                <ReferenceLine
                  x={boundary}
                  stroke="var(--chart-2)"
                  strokeDasharray="4 4"
                  label={{
                    value: boundaryLabel || panel.chart?.comparison?.label || "",
                    position: "insideTopRight",
                    fontSize: 9,
                    fill: "var(--muted-foreground)",
                  }}
                />
              )}
              <Tooltip content={<ChartTooltip panel={panel} />} />
              {ys.map((y, i) => (
                <Line
                  key={y}
                  type="monotone"
                  dataKey={y}
                  name={y}
                  stroke={COLORS[i % COLORS.length]}
                  strokeWidth={2.5}
                  isAnimationActive={false}
                  dot={(props: {
                    cx?: number;
                    cy?: number;
                    payload?: Record<string, unknown>;
                    index?: number;
                  }) => (
                    <circle
                      key={props.index}
                      cx={props.cx}
                      cy={props.cy}
                      r={props.payload?.["is_anomaly"] === true ? 4 : 0}
                      fill="var(--chart-1)"
                      stroke="var(--card)"
                      strokeWidth={2}
                    />
                  )}
                />
              ))}
            </LineChart>
          )}
        </ResponsiveContainer>
      </div>
      <details className="dashboard-data-details">
        <summary>
          View data <ChevronDown size={13} />
        </summary>
        <PanelTable panel={panel} />
      </details>
    </>
  );
}

export function PanelCard({ panel }: { panel: ApiPanel }) {
  const wide =
    panel.type === "kpi_row" ||
    panel.type === "delta_table" ||
    (panel.type === "table" && !panel.variant) ||
    panel.type === "bar";
  return (
    <section
      id={`panel-${panel.id}`}
      className={`dashboard-panel${wide ? " dashboard-panel-wide" : ""}`}
      aria-label={panel.title}
    >
      <div className="dashboard-panel-heading">
        <div>
          <div className="dashboard-panel-meta">
            <span>Panel {panel.id}</span>
            {panel.variant && <span className="badge neutral">{panel.variant}</span>}
          </div>
          <h2>{panel.title}</h2>
        </div>
        {panel.unit && <span className="badge neutral dashboard-unit">{panel.unit}</span>}
      </div>
      {panel.status === "failed" ? (
        <div className="dashboard-panel-failed" role="status">
          <Info size={19} />
          <p>{panel.error}</p>
        </div>
      ) : panel.type === "kpi_row" ? (
        <KpiCards panel={panel} />
      ) : panel.type === "line" ? (
        <PanelChart panel={panel} />
      ) : panel.type === "waterfall" ||
        panel.variant === "volume_basket" ||
        panel.variant === "fx" ? (
        <PanelChart panel={panel} waterfall />
      ) : (
        <PanelTable panel={panel} />
      )}
      {panel.takeaway && <p className="dashboard-takeaway">{panel.takeaway}</p>}
      <details className="dashboard-receipts">
        <summary>
          <FileCode2 size={14} /> Receipts <span>{panel.display_rows.length} rows</span>
          <ChevronDown size={14} />
        </summary>
        <div className="receipt-content">
          {panel.sql && (
            <>
              <div className="sql-header">SQL</div>
              <pre className="sql-code">
                <code>{panel.sql}</code>
              </pre>
            </>
          )}
          {panel.executed_sql && (
            <>
              <div className="sql-header">Executed SQL</div>
              <pre className="sql-code">
                <code>{panel.executed_sql}</code>
              </pre>
            </>
          )}
        </div>
      </details>
    </section>
  );
}
