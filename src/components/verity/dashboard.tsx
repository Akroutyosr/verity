import { Link } from "@tanstack/react-router";
import { ArrowLeft, ChevronDown, Info } from "lucide-react";
import { isContractVersionMismatch } from "@/lib/api-schema";
import type { StoredDashboard } from "@/lib/dashboard-store";
import { formatCellValue, VersionMismatchBanner } from "./evidence";
import { ConfidenceBadge, PanelCard } from "./dashboard-panels";

export function DashboardView({ entry }: { entry: StoredDashboard }) {
  const { spec } = entry;
  const allNotes = Array.from(new Set([...entry.notes, ...spec.notes]));
  const premiseFalse = spec.facts.some(
    (fact) => fact.id.includes("premise") && fact.evidence["premise_false"] === true,
  );
  const broad = spec.facts.find((fact) => fact.id === "broad_based_change");
  const factGroups = new Map<string, typeof spec.facts>();
  for (const fact of spec.facts) {
    const tool = formatCellValue(fact.evidence["tool"]);
    factGroups.set(tool, [...(factGroups.get(tool) ?? []), fact]);
  }
  const min = broad?.evidence["min_pct_change"];
  const max = broad?.evidence["max_pct_change"];
  return (
    <main className="dashboard-main api-dashboard">
      <Link to="/chat" className="dashboard-back">
        <ArrowLeft size={15} /> Back to chat
      </Link>
      {isContractVersionMismatch(entry.contract_version) && (
        <VersionMismatchBanner version={entry.contract_version} />
      )}
      <header className="dashboard-header">
        <div className="dashboard-title-row">
          <h1>{spec.title}</h1>
          <ConfidenceBadge spec={spec} />
        </div>
        <div className={premiseFalse ? "dashboard-headline dashboard-info" : "dashboard-headline"}>
          {premiseFalse && <Info size={24} aria-hidden="true" />}
          <p>{spec.headline}</p>
        </div>
        {spec.filters.length > 0 && (
          <div className="dashboard-scope" aria-label="Dashboard scope">
            {spec.filters.map(
              (filter, i) =>
                filter["label"] != null && <span key={i}>{formatCellValue(filter["label"])}</span>,
            )}
          </div>
        )}
      </header>
      {broad && (
        <aside className="dashboard-broad-callout" aria-label="Broad-based change">
          <Info size={21} />
          <div>
            <h2>Broad-based change</h2>
            <p>{broad.label}</p>
            {typeof min === "number" && typeof max === "number" && (
              <span className="dashboard-range">
                {min.toFixed(1)}% to {max.toFixed(1)}%
              </span>
            )}
          </div>
        </aside>
      )}
      <div className="dashboard-panel-grid">
        {spec.panels.map((panel) => (
          <PanelCard key={panel.id} panel={panel} />
        ))}
      </div>
      {spec.facts.length > 0 && (
        <details className="dashboard-facts">
          <summary>
            Key facts <ChevronDown size={16} />
          </summary>
          <div>
            {Array.from(factGroups, ([tool, facts]) => (
              <section key={tool}>
                {tool && <h3>{tool.replaceAll("_", " ")}</h3>}
                <ul>
                  {facts.map((fact) => (
                    <li key={fact.id}>{fact.label}</li>
                  ))}
                </ul>
              </section>
            ))}
          </div>
        </details>
      )}
      {allNotes.length > 0 && (
        <section className="dashboard-notes" aria-label="Notes">
          <h2>Notes</h2>
          <ul>
            {allNotes.map((note, i) => (
              <li key={i}>{note}</li>
            ))}
          </ul>
        </section>
      )}
      {spec.insights.length > 0 && (
        <section className="dashboard-extra">
          <h2>Insights</h2>
          {spec.insights.map((insight, i) => (
            <article key={i}>
              <span className="badge confidence">{insight.confidence}</span>
              <p>{insight.text}</p>
              <div>
                {insight.evidence_panel_ids.map((id) => (
                  <a key={id} href={`#panel-${id}`}>
                    Panel {id}
                  </a>
                ))}
              </div>
            </article>
          ))}
        </section>
      )}
      {spec.recommendations.length > 0 && (
        <section className="dashboard-extra">
          <h2>Recommendations</h2>
          <ol>
            {spec.recommendations.map((rec, i) => (
              <li key={i}>
                <strong>{rec.action}</strong>
                <span className="badge impact">{rec.impact}</span>
                <p>{rec.caveat}</p>
                <div>
                  {rec.evidence_panel_ids.map((id) => (
                    <a key={id} href={`#panel-${id}`}>
                      Panel {id}
                    </a>
                  ))}
                </div>
              </li>
            ))}
          </ol>
        </section>
      )}
    </main>
  );
}
