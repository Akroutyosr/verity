import { Link, useRouterState } from "@tanstack/react-router";
import { useEffect, useState, type ReactNode } from "react";
import {
  ArrowUpRight,
  BarChart3,
  BookOpen,
  ChevronsUpDown,
  Database,
  LayoutDashboard,
  Menu,
  MessageSquare,
  Moon,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  ShieldCheck,
  Sparkles,
  Sun,
  X,
} from "lucide-react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { isMockMode } from "@/lib/api";
import { isContractVersionMismatch } from "@/lib/api-schema";
import { useMeta } from "@/lib/use-meta";
import { VersionMismatchBanner } from "./evidence";

export function VerityMark({ small = false }: { small?: boolean }) {
  return (
    <span className={`verity-mark ${small ? "small" : ""}`}>
      <svg viewBox="0 0 32 32" fill="none" aria-hidden="true">
        <path d="M16 3v26M3 16h26M7 7l18 18M7 25L25 7" stroke="currentColor" strokeWidth="5" />
        <circle cx="16" cy="16" r="4" fill="currentColor" />
      </svg>
    </span>
  );
}

export function Shell({ children }: { children: ReactNode }) {
  const path = useRouterState({ select: (s) => s.location.pathname });
  const { data: meta } = useMeta();
  const [dark, setDark] = useState(false);
  const [ready, setReady] = useState(false);
  const [menu, setMenu] = useState(false);
  const [guide, setGuide] = useState(false);
  const [collapsed, setCollapsed] = useState(false);

  useEffect(() => {
    setDark(document.documentElement.classList.contains("dark"));
    setReady(true);
  }, []);
  useEffect(() => {
    if (ready) document.documentElement.classList.toggle("dark", dark);
  }, [dark, ready]);

  const mock = isMockMode();
  const datasetName = meta?.dataset ?? "Dataset";
  const datasetHeaderLabel = meta?.description?.trim() || meta?.dataset || "Dataset";
  const datasetDesc = meta?.description ?? "Evidence-first analytics workspace";
  const datasetInitial = datasetName.slice(0, 1).toUpperCase() || "V";
  const examples = meta?.example_questions ?? [];
  const capabilities = meta?.capabilities;
  const pageLabel =
    path === "/" ? "Home" : path.startsWith("/dashboard") ? "Dashboard" : "Ask Verity";

  return (
    <div className={`app-shell ${collapsed ? "sidebar-collapsed" : ""}`}>
      <aside className={`sidebar ${menu ? "mobile-open" : ""}`}>
        <Link to="/" className="brand" onClick={() => setMenu(false)}>
          <VerityMark />
          <span>
            verity<span className="brand-dot">.</span>
          </span>
        </Link>
        <button
          className="mobile-close icon-button"
          aria-label="Close navigation"
          onClick={() => setMenu(false)}
        >
          <X size={18} />
        </button>
        <div className="workspace" title={datasetDesc}>
          <span className="workspace-avatar">{datasetInitial}</span>
          <div>
            <strong>{datasetName}</strong>
            <span>{mock ? "Mock mode" : "Connected API"}</span>
          </div>
          <ChevronsUpDown size={14} />
        </div>
        <Link
          className="new-analysis"
          to="/chat"
          search={{ new: true }}
          onClick={() => setMenu(false)}
        >
          <Plus size={16} /> New conversation <span className="keyboard-shortcut">↗</span>
        </Link>
        <div className="nav-label">WORKSPACE</div>
        <nav aria-label="Main navigation">
          <Link
            to="/"
            className={`nav-item ${path === "/" ? "selected" : ""}`}
            onClick={() => setMenu(false)}
          >
            <LayoutDashboard size={17} /> Home <span className="nav-dot" />
          </Link>
          <Link
            to="/chat"
            className={`nav-item ${path === "/chat" ? "selected" : ""}`}
            onClick={() => setMenu(false)}
          >
            <MessageSquare size={17} /> Ask Verity
          </Link>
          {capabilities?.saved_dashboards && (
            <div className="nav-item">
              <Database size={17} /> Saved dashboards
            </div>
          )}
        </nav>
        {examples.length > 0 && (
          <>
            <div className="nav-label recent-label">
              EXAMPLES <span>⌄</span>
            </div>
            {examples.slice(0, 6).map((prompt) => (
              <Link
                key={prompt}
                to="/chat"
                search={{ prompt }}
                className="recent-item"
                onClick={() => setMenu(false)}
              >
                <MessageSquare size={14} />
                <span>{prompt}</span>
              </Link>
            ))}
          </>
        )}
        <div className="sidebar-bottom">
          <div className="trust-card">
            <ShieldCheck size={20} />
            <strong>Answers. With evidence.</strong>
            <p>
              Every insight has a paper trail.
              <br />
              No black boxes. No guesswork.
            </p>
            <button onClick={() => setGuide(true)}>
              Meet Verity <ArrowUpRight size={13} />
            </button>
          </div>
          <button className="nav-item guide-button" onClick={() => setGuide(true)}>
            <BookOpen size={16} /> Quick guide <ArrowUpRight size={14} />
          </button>
        </div>
      </aside>
      {menu && (
        <button
          className="nav-backdrop"
          aria-label="Dismiss navigation"
          onClick={() => setMenu(false)}
        />
      )}
      <div className="main-shell">
        <header className="topbar">
          <div className="breadcrumb">
            <button
              className="desktop-collapse icon-button"
              aria-label={collapsed ? "Expand sidebar" : "Collapse sidebar"}
              onClick={() => setCollapsed((c) => !c)}
            >
              {collapsed ? <PanelLeftOpen size={19} /> : <PanelLeftClose size={19} />}
            </button>
            <button
              className="mobile-menu icon-button"
              aria-label="Open navigation"
              onClick={() => setMenu(true)}
            >
              <Menu size={19} />
            </button>
            <BarChart3 size={16} />
            <span>{datasetHeaderLabel}</span>
            <span className="breadcrumb-slash">/</span>
            <strong>{pageLabel}</strong>
          </div>
          <div className="topbar-right">
            {mock && (
              <span className="demo-pill">
                <span />
                Mock mode
              </span>
            )}
            <span className="topbar-divider" />
            {ready && (
              <button
                className="icon-button theme-button"
                aria-label={dark ? "Switch to light mode" : "Switch to dark mode"}
                onClick={() => setDark((d) => !d)}
              >
                {dark ? <Sun size={17} /> : <Moon size={17} />}
              </button>
            )}
          </div>
        </header>
        {meta && isContractVersionMismatch(meta.contract_version) && (
          <div className="px-4 pt-3">
            <VersionMismatchBanner version={meta.contract_version} />
          </div>
        )}
        {children}
        <footer className="app-footer">
          <span>
            <ShieldCheck size={13} /> Grounded in data. Explained by Verity.
          </span>
          <span>
            {mock ? "Mock mode · Local API example responses" : `Dataset: ${datasetName}`}
          </span>
        </footer>
      </div>
      <Dialog open={guide} onOpenChange={setGuide}>
        <DialogContent>
          <DialogHeader>
            <DialogTitle className="flex items-center gap-2">
              <Sparkles size={20} /> Meet your analytics copilot
            </DialogTitle>
            <DialogDescription>Answers you can inspect, not just accept.</DialogDescription>
          </DialogHeader>
          <div className="guide-content">
            <p>
              <LayoutDashboard size={20} />
              <span>
                <strong>Explore datasets</strong>
                Active dataset: {datasetName}. {datasetDesc}
              </span>
            </p>
            <p>
              <MessageSquare size={20} />
              <span>
                <strong>Ask a plain-English question</strong>
                Get answers, clarifications, refusals, or full diagnostic dashboards.
              </span>
            </p>
            <p>
              <Database size={20} />
              <span>
                <strong>Follow the evidence</strong>
                Open any receipt to inspect SQL, executed SQL, row cap, repairs, and timings.
              </span>
            </p>
          </div>
        </DialogContent>
      </Dialog>
    </div>
  );
}
