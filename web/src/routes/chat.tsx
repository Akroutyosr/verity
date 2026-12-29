import { createFileRoute } from "@tanstack/react-router";
import { Chat } from "@/components/verity/chat";
import { Shell } from "@/components/verity/shell";

export const Route = createFileRoute("/chat")({
  validateSearch: (search: Record<string, unknown>): { new?: boolean; prompt?: string } => ({
    ...(search["new"] === true || search["new"] === "true" ? { new: true } : {}),
    ...(typeof search["prompt"] === "string" ? { prompt: search["prompt"] } : {}),
  }),
  head: () => ({
    meta: [
      { title: "Ask Verity — Evidence-first analytics" },
      {
        name: "description",
        content:
          "Ask plain-English questions and inspect data-backed answers with tables, SQL receipts, and transparent clarification states.",
      },
      { property: "og:title", content: "Ask Verity — Evidence-first analytics" },
      {
        property: "og:description",
        content: "Plain-English questions. Data-backed answers. A receipt for every insight.",
      },
      { property: "og:type", content: "website" },
      { name: "twitter:card", content: "summary_large_image" },
    ],
  }),
  component: ChatPage,
});

function ChatPage() {
  const search = Route.useSearch();
  return (
    <Shell>
      <Chat fresh={search.new ?? false} prompt={search.prompt ?? ""} />
    </Shell>
  );
}
