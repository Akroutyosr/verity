import { useState } from "react";
import { Check, Clock3, Copy, FileCode2, Rows3, ShieldCheck, Wrench } from "lucide-react";
import { isMockMode } from "@/lib/api";
import type { Timings } from "@/lib/api-schema";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";

export type ApiReceipt = {
  sql?: string | null;
  executed_sql?: string | null;
  row_cap?: number | null;
  repairs?: unknown[];
  sql_path?: string | null;
  timings?: Timings | null;
  row_count?: number;
};

export function formatCellValue(value: unknown): string {
  if (value === null || value === undefined) return "";
  if (typeof value === "boolean") return value ? "true" : "false";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

export function ReceiptContent({ receipt }: { receipt: ApiReceipt }) {
  const [copied, setCopied] = useState<"sql" | "executed" | null>(null);
  const copy = async (text: string, which: "sql" | "executed") => {
    try {
      await navigator.clipboard.writeText(text);
      setCopied(which);
      window.setTimeout(() => setCopied(null), 1500);
    } catch {
      setCopied(null);
    }
  };

  const repairsCount = receipt.repairs?.length ?? 0;

  return (
    <div className="receipt-content">
      <div className="receipt-stats">
        {typeof receipt.row_count === "number" && (
          <span>
            <Rows3 size={16} />
            <strong>{receipt.row_count}</strong> {receipt.row_count === 1 ? "row" : "rows"}
          </span>
        )}
        {receipt.row_cap !== null && receipt.row_cap !== undefined && (
          <span>
            <Rows3 size={16} />
            cap <strong>{receipt.row_cap}</strong>
          </span>
        )}
        {receipt.timings && (
          <span>
            <Clock3 size={16} />
            <strong>{receipt.timings.total_ms}</strong> ms (llm {receipt.timings.llm_ms} ms)
          </span>
        )}
        {receipt.sql_path && <span className="badge neutral">{receipt.sql_path}</span>}
        {repairsCount > 0 && (
          <span>
            <Wrench size={14} />
            <strong>{repairsCount}</strong> repair{repairsCount === 1 ? "" : "s"}
          </span>
        )}
      </div>

      {receipt.sql && (
        <>
          <div className="sql-header">
            <span>
              <FileCode2 size={15} /> SQL
            </span>
            <button
              className="icon-button"
              onClick={() => void copy(receipt.sql ?? "", "sql")}
              aria-label="Copy SQL"
            >
              {copied === "sql" ? <Check size={15} /> : <Copy size={15} />}
            </button>
          </div>
          <pre className="sql-code">
            <code>{receipt.sql}</code>
          </pre>
        </>
      )}

      {receipt.executed_sql && receipt.executed_sql !== receipt.sql && (
        <>
          <div className="sql-header">
            <span>
              <FileCode2 size={15} /> Executed SQL
            </span>
            <button
              className="icon-button"
              onClick={() => void copy(receipt.executed_sql ?? "", "executed")}
              aria-label="Copy executed SQL"
            >
              {copied === "executed" ? <Check size={15} /> : <Copy size={15} />}
            </button>
          </div>
          <pre className="sql-code">
            <code>{receipt.executed_sql}</code>
          </pre>
        </>
      )}

      {repairsCount > 0 && (
        <div className="receipt-note">
          <Wrench size={15} />
          <p>{receipt.repairs?.map((r) => formatCellValue(r)).join("; ")}</p>
        </div>
      )}

      {isMockMode() && (
        <p className="receipt-disclaimer">Mock mode: receipt from local API example response.</p>
      )}
    </div>
  );
}

export function EvidenceDrawer({
  selected,
  onClose,
}: {
  selected: { title: string; receipt: ApiReceipt } | null;
  onClose: () => void;
}) {
  return (
    <Sheet
      open={!!selected}
      onOpenChange={(open) => {
        if (!open) onClose();
      }}
    >
      <SheetContent className="evidence-sheet">
        <SheetHeader>
          <span className="eyebrow">THE PAPER TRAIL</span>
          <SheetTitle>Receipts</SheetTitle>
          <SheetDescription>{selected?.title}</SheetDescription>
        </SheetHeader>
        {selected && <ReceiptContent receipt={selected.receipt} />}
      </SheetContent>
    </Sheet>
  );
}

export function VersionMismatchBanner({ version }: { version: string }) {
  return (
    <div
      role="alert"
      className="mb-3 rounded-lg border border-amber-500/40 bg-amber-500/10 px-3 py-2 text-xs text-amber-800 dark:text-amber-200"
    >
      <strong>API version mismatch:</strong> expected contract v1, received v{version}. Attempting
      to render anyway.
    </div>
  );
}
