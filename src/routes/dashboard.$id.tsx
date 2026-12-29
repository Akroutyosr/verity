import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowLeft } from "lucide-react";
import { Shell } from "@/components/verity/shell";
import { DashboardView } from "@/components/verity/dashboard";
import { getDashboard } from "@/lib/dashboard-store";

export const Route = createFileRoute("/dashboard/$id")({
  head: () => ({
    meta: [
      { title: "Dashboard — Verity" },
      { name: "description", content: "Evidence-backed diagnostic dashboard." },
    ],
  }),
  component: DashboardPage,
});

function DashboardPage() {
  const { id } = Route.useParams();
  const entry = getDashboard(id);

  return (
    <Shell>
      {entry ? (
        <DashboardView entry={entry} />
      ) : (
        <main className="dashboard-main">
          <div className="rounded-xl border border-border bg-card p-6 space-y-3">
            <h1 className="text-xl font-semibold">Dashboard not found</h1>
            <p className="text-sm text-muted-foreground">
              This dashboard is no longer available in this session. Ask a question in chat to
              generate a new one.
            </p>
            <Link to="/chat" className="secondary-button inline-flex items-center gap-1">
              <ArrowLeft size={14} /> Go to chat
            </Link>
          </div>
        </main>
      )}
    </Shell>
  );
}
