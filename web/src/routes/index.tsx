import { createFileRoute, Link } from "@tanstack/react-router";
import { ArrowRight, Sparkles } from "lucide-react";
import { Shell } from "@/components/verity/shell";
import { useMeta } from "@/lib/use-meta";

export const Route = createFileRoute("/")({
  head: () => ({
    meta: [
      { title: "Verity — Evidence-first analytics" },
      {
        name: "description",
        content: "Ask plain-English questions and inspect data-backed answers with SQL receipts.",
      },
      { property: "og:title", content: "Verity — Evidence-first analytics" },
      {
        property: "og:description",
        content: "Grounded in data. Explained by Verity. Explore evidence-first analytics.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: Index,
});

function Index() {
  const { data: meta, isLoading, isError, error } = useMeta();
  const datasetName = meta?.dataset ?? "Dataset";
  const datasetDesc =
    meta?.description ?? "Ask plain-English questions and get evidence-backed answers.";
  const examples = meta?.example_questions ?? [];

  return (
    <Shell>
      <main className="chat-main">
        <div className="chat-layout is-empty">
          <div className="message-scroll" aria-label="Welcome">
            <div className="message-list">
              <div className="chat-welcome">
                <div className="glass-orb" aria-hidden="true">
                  <span />
                </div>
                <span className="welcome-eyebrow">{datasetName.toUpperCase()}</span>
                <h2>What would you like to know?</h2>
                <p>{isLoading ? "Loading dataset metadata…" : datasetDesc}</p>

                {isError && (
                  <p className="mt-3 text-sm text-destructive" role="alert">
                    {error instanceof Error ? error.message : "Unable to load dataset metadata."}
                  </p>
                )}

                {examples.length > 0 && (
                  <div className="example-grid">
                    {examples.map((question, index) => (
                      <Link
                        key={question}
                        to="/chat"
                        search={{ prompt: question }}
                        className="flex flex-col items-start gap-2 rounded-2xl border border-border bg-card p-4 text-left no-underline transition-colors hover:border-primary/40"
                      >
                        <span className={`example-icon tone-${index % 4}`}>
                          <Sparkles size={18} />
                        </span>
                        <strong className="text-sm font-medium">{question}</strong>
                        <span className="inline-flex items-center gap-1 text-xs text-muted-foreground">
                          Ask Verity <ArrowRight size={12} />
                        </span>
                      </Link>
                    ))}
                  </div>
                )}

                <div className="mt-6">
                  <Link to="/chat" className="primary-button">
                    <Sparkles size={15} /> Open Ask Verity
                  </Link>
                </div>
              </div>
            </div>
          </div>
        </div>
      </main>
    </Shell>
  );
}
