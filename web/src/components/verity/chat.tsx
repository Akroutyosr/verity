import { useEffect, useRef, useState, type FormEvent } from "react";
import { Link } from "@tanstack/react-router";
import {
  ArrowRight,
  ArrowUp,
  ChevronDown,
  CircleAlert,
  FileCode2,
  LayoutDashboard,
  LoaderCircle,
  SearchX,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Square,
} from "lucide-react";
import { ask, isMockMode, resume } from "@/lib/api";
import {
  isContractVersionMismatch,
  type AnswerResponse,
  type ApiResponse,
  type DashboardResponse,
} from "@/lib/api-schema";
import { saveDashboard } from "@/lib/dashboard-store";
import { formatRowCount, summaryOf } from "@/lib/summary";
import { useMeta } from "@/lib/use-meta";
import { formatCellValue, ReceiptContent, VersionMismatchBanner } from "./evidence";
import { VerityMark } from "./shell";
import { ConfidenceBadge, KpiCards } from "./dashboard-panels";

type AssistantEntry = {
  role: "assistant";
  response: ApiResponse;
  dashboardId?: string;
  retryQuestion?: string;
};

type Message = { role: "user"; content: string } | AssistantEntry;

export function Chat({ fresh = false, prompt = "" }: { fresh?: boolean; prompt?: string }) {
  const { data: meta } = useMeta();
  const [messages, setMessages] = useState<Message[]>([]);
  const [input, setInput] = useState(prompt);
  const [threadId, setThreadId] = useState<string | null>(null);
  const [pending, setPending] = useState(false);
  const [elapsedSec, setElapsedSec] = useState(0);
  const [notice, setNotice] = useState("");
  const abortRef = useRef<AbortController | null>(null);
  const bottom = useRef<HTMLDivElement>(null);
  const inputRef = useRef<HTMLTextAreaElement>(null);

  useEffect(() => {
    abortRef.current?.abort();
    abortRef.current = null;
    setMessages([]);
    setThreadId(null);
    setPending(false);
    setElapsedSec(0);
    setNotice("");
    setInput(prompt);
  }, [fresh, prompt]);

  useEffect(() => {
    if (!pending) return;
    const started = Date.now();
    const timer = window.setInterval(() => {
      setElapsedSec(Math.floor((Date.now() - started) / 1000));
    }, 1000);
    return () => window.clearInterval(timer);
  }, [pending]);

  useEffect(() => {
    bottom.current?.scrollIntoView({ behavior: "instant", block: "nearest" });
  }, [messages, pending]);

  useEffect(() => {
    return () => {
      abortRef.current?.abort();
    };
  }, []);

  const handleResponse = (
    response: ApiResponse,
    questionForContext: string,
    replaceIndex?: number,
  ) => {
    if (typeof response["thread_id"] === "string" && response["thread_id"]) {
      setThreadId(response["thread_id"]);
    }

    let dashboardId: string | undefined;
    if (response.status === "dashboard") {
      dashboardId = saveDashboard(response, questionForContext).id;
    }

    const entry: AssistantEntry = {
      role: "assistant",
      response,
      ...(dashboardId ? { dashboardId } : {}),
      ...(response.status === "error" ? { retryQuestion: questionForContext } : {}),
    };

    setMessages((prev) => {
      if (replaceIndex !== undefined && replaceIndex >= 0 && replaceIndex < prev.length) {
        const next = [...prev];
        next[replaceIndex] = entry;
        return next;
      }
      return [...prev, entry];
    });
  };

  const runAsk = async (text: string, replaceIndex?: number) => {
    const trimmed = text.trim();
    if (!trimmed || pending) return;
    const isRetry = replaceIndex !== undefined;
    setNotice("");
    if (!isRetry) setInput("");
    setElapsedSec(0);
    setPending(true);
    if (!isRetry) {
      setMessages((prev) => [...prev, { role: "user", content: trimmed }]);
    }

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const response = await ask(trimmed, threadId, controller.signal);
      if (controller.signal.aborted) return;
      handleResponse(response, trimmed, replaceIndex);
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        setNotice("Request stopped.");
      } else {
        const errorEntry: AssistantEntry = {
          role: "assistant",
          response: {
            contract_version: "1",
            notes: [],
            status: "error",
            message: err instanceof Error ? err.message : "Something went wrong.",
          },
          retryQuestion: trimmed,
        };
        setMessages((prev) => {
          if (replaceIndex !== undefined && replaceIndex >= 0 && replaceIndex < prev.length) {
            const next = [...prev];
            next[replaceIndex] = errorEntry;
            return next;
          }
          return [...prev, errorEntry];
        });
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setPending(false);
    }
  };

  const runResume = async (option: string, activeThreadId: string | null) => {
    if (!option.trim() || pending) return;
    const tid = activeThreadId ?? threadId ?? "";
    setNotice("");
    setElapsedSec(0);
    setPending(true);
    setMessages((prev) => [...prev, { role: "user", content: option }]);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      const response = await resume(tid, option, controller.signal);
      if (controller.signal.aborted) return;
      handleResponse(response, option);
    } catch (err) {
      if (err instanceof Error && err.name === "AbortError") {
        setNotice("Request stopped.");
      } else {
        setMessages((prev) => [
          ...prev,
          {
            role: "assistant",
            response: {
              contract_version: "1",
              notes: [],
              status: "error",
              message: err instanceof Error ? err.message : "Unable to resume.",
            },
            retryQuestion: option,
          },
        ]);
      }
    } finally {
      if (abortRef.current === controller) {
        abortRef.current = null;
      }
      setPending(false);
    }
  };

  const stopRequest = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setPending(false);
    setNotice("Request stopped.");
  };

  const startNewConversation = () => {
    abortRef.current?.abort();
    abortRef.current = null;
    setMessages([]);
    setThreadId(null);
    setPending(false);
    setElapsedSec(0);
    setNotice("");
    setInput("");
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void runAsk(input);
  };

  const examples = meta?.example_questions ?? [];
  const datasetName = meta?.dataset ?? "Dataset";
  const datasetDesc = meta?.description ?? "Ask a plain-English question about your data.";
  const mock = isMockMode();

  return (
    <main className="chat-main">
      <div className="page-heading chat-heading">
        <div>
          <div className="page-kicker">
            <span /> {datasetName.toUpperCase()}
          </div>
          <h1>
            Ask better. Know more<span className="heading-dot">.</span>
          </h1>
          <p>{datasetDesc}</p>
        </div>
        <span className="badge neutral">
          <ShieldCheck size={13} /> Read-only analysis
        </span>
      </div>

      <div className={`chat-layout ${!messages.length ? "is-empty" : ""}`}>
        <div className="chat-topline">
          <span>
            <VerityMark small /> {datasetName}
          </span>
          <button type="button" className="receipt-link" onClick={startNewConversation}>
            New conversation
          </button>
        </div>

        <div className="message-scroll" aria-label="Conversation">
          <div className="message-list">
            {!messages.length && (
              <div className="chat-welcome">
                <div className="glass-orb" aria-hidden="true">
                  <span />
                </div>
                <span className="welcome-eyebrow">EVIDENCE-FIRST ANALYTICS</span>
                <h2>What would you like to know?</h2>
                <p>{datasetDesc}</p>
                {examples.length > 0 && (
                  <div className="example-grid">
                    {examples.map((question, index) => (
                      <button
                        key={question}
                        type="button"
                        onClick={() => {
                          setInput(question);
                          inputRef.current?.focus();
                        }}
                      >
                        <span className={`example-icon tone-${index % 4}`}>
                          <Sparkles size={18} />
                        </span>
                        <strong>{question}</strong>
                        <span>
                          Try example <ArrowUpRightIcon />
                        </span>
                      </button>
                    ))}
                  </div>
                )}
              </div>
            )}

            {messages.map((message, index) =>
              message.role === "user" ? (
                <div className="user-message" key={index}>
                  <div>{message.content}</div>
                  <span className="top-avatar">You</span>
                </div>
              ) : (
                <div className="assistant-message" key={index}>
                  <VerityMark small />
                  <div className="assistant-content">
                    <div className="assistant-name">
                      Verity <span>Evidence-first analytics</span>
                    </div>
                    {isContractVersionMismatch(message.response.contract_version) && (
                      <VersionMismatchBanner version={message.response.contract_version} />
                    )}
                    <AssistantBody
                      entry={message}
                      isLatest={index === messages.length - 1}
                      pending={pending}
                      onResume={runResume}
                      onRetry={(q) => void runAsk(q, index)}
                    />
                  </div>
                </div>
              ),
            )}

            {pending && (
              <div className="assistant-message">
                <VerityMark small />
                <div className="assistant-content loading-answer" role="status">
                  <div className="assistant-name">
                    Verity <span>Working</span>
                  </div>
                  <div className="loading-current">
                    <LoaderCircle size={16} className="spinner" /> Working on it…{" "}
                    <span className="text-muted-foreground">({elapsedSec}s)</span>
                  </div>
                  <button type="button" className="secondary-button mt-2" onClick={stopRequest}>
                    <Square size={12} /> Stop
                  </button>
                </div>
              </div>
            )}

            {notice && (
              <p className="cancel-notice" role="status">
                {notice}
              </p>
            )}
            <div ref={bottom} />
          </div>
        </div>

        <div className="composer-area">
          <form className="composer" onSubmit={submit}>
            <div className="composer-input">
              <Sparkles size={19} />
              <textarea
                ref={inputRef}
                aria-label="Ask Verity a question"
                placeholder="Ask anything about your data…"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter" && !e.shiftKey) {
                    e.preventDefault();
                    void runAsk(input);
                  }
                }}
                rows={2}
                disabled={pending}
              />
            </div>
            <div className="composer-footer">
              <span>
                <ShieldCheck size={12} /> Your data does the math. Verity explains it.
              </span>
              {pending ? (
                <button
                  type="button"
                  className="send-button"
                  aria-label="Stop request"
                  onClick={stopRequest}
                >
                  <Square size={14} />
                </button>
              ) : (
                <button
                  type="submit"
                  className="send-button"
                  aria-label="Send question"
                  disabled={!input.trim()}
                >
                  <ArrowUp size={18} />
                </button>
              )}
            </div>
          </form>
          {mock && (
            <div className="composer-disclaimer">
              Demo responses from local JSON (mock mode). Set VITE_API_URL to connect to the live
              Verity API.
            </div>
          )}
        </div>
      </div>
    </main>
  );
}

function NotesChips({ notes }: { notes: string[] }) {
  if (!notes.length) return null;
  return (
    <div className="mb-3 flex flex-wrap gap-1.5" aria-label="Notes">
      {notes.map((note, idx) => (
        <span key={`${idx}-${note}`} className="badge neutral">
          {note}
        </span>
      ))}
    </div>
  );
}

export function AnswerView({ response }: { response: AnswerResponse }) {
  const columns =
    response.columns.length > 0
      ? response.columns
      : response.display_rows[0]
        ? Object.keys(response.display_rows[0])
        : [];

  const summaryText =
    response.summary && response.summary.trim().length > 0
      ? response.summary
      : summaryOf(response.answer);

  const receipts = {
    sql: response.sql ?? response.receipts?.sql ?? null,
    executed_sql: response.executed_sql ?? response.receipts?.executed_sql ?? null,
    row_cap: response.row_cap ?? response.receipts?.row_cap ?? null,
    repairs: response.repairs.length ? response.repairs : (response.receipts?.repairs ?? []),
    sql_path: response.sql_path ?? null,
    timings: response.timings ?? null,
    row_count: response.display_rows.length,
  };

  if (response.display_rows.length === 0) {
    return (
      <div className="chat-state empty">
        <div className="state-icon">
          <SearchX size={22} />
        </div>
        <h3>No matching rows</h3>
        <p>{summaryText}</p>
        <NotesChips notes={response.notes} />
        <details className="chat-receipt mt-3 w-full">
          <summary>
            <FileCode2 size={14} /> Receipts
            <span>0 rows{response.timings ? ` · ${response.timings.total_ms} ms` : ""}</span>
            <ChevronDown size={15} />
          </summary>
          <ReceiptContent receipt={receipts} />
        </details>
      </div>
    );
  }

  return (
    <>
      <NotesChips notes={response.notes} />
      <p className="answer-summary">{summaryText}</p>
      <div className="answer-table-wrap">
        <table className="answer-table" aria-label="Query results">
          <thead>
            <tr>
              {columns.map((col) => (
                <th key={col}>{col}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {response.display_rows.map((row, rowIdx) => (
              <tr key={rowIdx}>
                {columns.map((col) => (
                  <td key={`${rowIdx}-${col}`}>{formatCellValue(row[col])}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <details className="chat-receipt">
        <summary>
          <FileCode2 size={14} /> Receipts
          <span>
            {formatRowCount(response.display_rows.length)}
            {response.timings ? ` · ${response.timings.total_ms} ms` : ""}
          </span>
          <ChevronDown size={15} />
        </summary>
        <ReceiptContent receipt={receipts} />
      </details>
    </>
  );
}

function DashboardSummaryCard({
  response,
  dashboardId,
}: {
  response: DashboardResponse;
  dashboardId?: string | undefined;
}) {
  const { spec } = response;
  const kpiPanel = spec.panels.find((p) => p.type === "kpi_row");
  const allNotes = Array.from(new Set([...response.notes, ...spec.notes]));

  return (
    <div className="inline-dashboard-summary">
      <div className="inline-dashboard-top">
        <ConfidenceBadge spec={spec} />
        <span className="badge neutral">{spec.panels.length} panels</span>
      </div>
      <p className="inline-dashboard-headline">{spec.headline}</p>
      {kpiPanel && kpiPanel.status !== "failed" && <KpiCards panel={kpiPanel} compact />}
      <NotesChips notes={allNotes} />
      {dashboardId && (
        <Link to="/dashboard/$id" params={{ id: dashboardId }} className="inline-dashboard-open">
          <LayoutDashboard size={15} /> Open full dashboard <ArrowRight size={15} />
        </Link>
      )}
    </div>
  );
}

function AssistantBody({
  entry,
  isLatest,
  pending,
  onResume,
  onRetry,
}: {
  entry: AssistantEntry;
  isLatest: boolean;
  pending: boolean;
  onResume: (option: string, threadId: string | null) => Promise<void>;
  onRetry: (question: string) => void;
}) {
  const { response } = entry;

  if (response.status === "answer") {
    return <AnswerView response={response} />;
  }

  if (response.status === "needs_input") {
    return (
      <div className="clarification">
        <p>{response.question}</p>
        <NotesChips notes={response.notes} />
        <span>Select an option to continue ({response.kind}).</span>
        <div>
          {response.options.map((option) => (
            <button
              type="button"
              className="secondary-button"
              key={option}
              disabled={pending || !isLatest}
              onClick={() => void onResume(option, response.thread_id)}
            >
              {option}
              <ArrowRight size={13} />
            </button>
          ))}
        </div>
      </div>
    );
  }

  if (response.status === "refused") {
    return (
      <div className="chat-state refused">
        <div className="state-icon">
          <ShieldAlert size={22} />
        </div>
        <h3>Request refused</h3>
        <p>{response.reason}</p>
        <NotesChips notes={response.notes} />
        <span>
          <ShieldCheck size={12} /> No unverified numbers returned
        </span>
      </div>
    );
  }

  if (response.status === "error") {
    return (
      <div className="chat-state error">
        <div className="state-icon">
          <CircleAlert size={22} />
        </div>
        <h3>Something went wrong</h3>
        <p>{response.message}</p>
        <NotesChips notes={response.notes} />
        {entry.retryQuestion && (
          <button
            type="button"
            className="secondary-button"
            disabled={pending}
            onClick={() => onRetry(entry.retryQuestion!)}
          >
            Retry <ArrowRight size={13} />
          </button>
        )}
      </div>
    );
  }

  return <DashboardSummaryCard response={response} dashboardId={entry.dashboardId} />;
}

function ArrowUpRightIcon() {
  return (
    <svg
      width="14"
      height="14"
      viewBox="0 0 24 24"
      fill="none"
      stroke="currentColor"
      strokeWidth="1.6"
      aria-hidden="true"
    >
      <path d="M7 17 17 7M7 7h10v10" />
    </svg>
  );
}
