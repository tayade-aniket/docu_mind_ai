import type { ReactNode } from "react";
import {
  Activity,
  BarChart3,
  BookOpen,
  FileSearch,
  FileText,
  FlaskConical,
  GitCompare,
  LayoutDashboard,
  MessageSquare,
  UploadCloud,
} from "lucide-react";

export type NavTab =
  | "dashboard"
  | "documents"
  | "upload"
  | "viewer"
  | "chat"
  | "citations"
  | "lab"
  | "evaluation"
  | "compare"
  | "performance";

interface LayoutProps {
  activeTab: NavTab;
  onSelectTab: (tab: NavTab) => void;
  readyStatus: boolean | null;
  children: ReactNode;
}

const NAV_ITEMS: Array<{ id: NavTab; label: string; icon: typeof LayoutDashboard }> = [
  { id: "dashboard", label: "Dashboard", icon: LayoutDashboard },
  { id: "documents", label: "Document Library", icon: FileText },
  { id: "upload", label: "Upload Documents", icon: UploadCloud },
  { id: "viewer", label: "Document Viewer", icon: BookOpen },
  { id: "chat", label: "AI Chat", icon: MessageSquare },
  { id: "citations", label: "Source & Citations", icon: FileSearch },
  { id: "lab", label: "Retrieval Lab", icon: FlaskConical },
  { id: "evaluation", label: "Evaluation", icon: BarChart3 },
  { id: "compare", label: "Exp. Comparison", icon: GitCompare },
  { id: "performance", label: "System Metrics", icon: Activity },
];

export function Layout({ activeTab, onSelectTab, readyStatus, children }: LayoutProps) {
  return (
    <div className="min-h-screen flex bg-slate-950 text-slate-100">
      <aside className="w-64 shrink-0 border-r border-slate-800 bg-slate-900/70 flex flex-col">
        <div className="p-5 border-b border-slate-800">
          <div className="flex items-center gap-2.5">
            <div className="h-8 w-8 rounded-lg bg-indigo-600 flex items-center justify-center font-bold text-white">
              DM
            </div>
            <div>
              <h1 className="font-semibold text-sm tracking-tight text-white">DocuMind AI</h1>
              <p className="text-[11px] text-slate-400">Eval-Driven Hybrid RAG</p>
            </div>
          </div>
        </div>

        <nav className="flex-1 p-3 space-y-1 overflow-y-auto" aria-label="Primary navigation">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const active = activeTab === item.id;
            return (
              <button
                key={item.id}
                onClick={() => onSelectTab(item.id)}
                className={`w-full flex items-center gap-2.5 px-3 py-2 rounded-lg text-sm transition-colors ${
                  active
                    ? "bg-indigo-600/20 text-indigo-300 border border-indigo-500/30 font-medium"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/60"
                }`}
              >
                <Icon className="h-4 w-4 shrink-0" />
                <span className="truncate">{item.label}</span>
              </button>
            );
          })}
        </nav>

        <div className="p-4 border-t border-slate-800 text-xs">
          <div className="flex items-center justify-between">
            <span className="text-slate-400">Backend API</span>
            <span
              className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full text-[11px] font-medium ${
                readyStatus === true
                  ? "bg-emerald-500/15 text-emerald-300"
                  : readyStatus === false
                    ? "bg-rose-500/15 text-rose-300"
                    : "bg-slate-800 text-slate-400"
              }`}
            >
              <span
                className={`h-1.5 w-1.5 rounded-full ${
                  readyStatus === true
                    ? "bg-emerald-400"
                    : readyStatus === false
                      ? "bg-rose-400"
                      : "bg-slate-500"
                }`}
              />
              {readyStatus === true ? "Ready" : readyStatus === false ? "Offline" : "Checking"}
            </span>
          </div>
        </div>
      </aside>

      <main className="flex-1 overflow-y-auto">
        <div className="max-w-7xl mx-auto p-6">{children}</div>
      </main>
    </div>
  );
}

export function MetricCard({
  label,
  value,
  sub,
}: {
  label: string;
  value: string | number;
  sub?: string;
}) {
  return (
    <div className="rounded-xl border border-slate-800 bg-slate-900/60 p-4">
      <div className="text-xs text-slate-400">{label}</div>
      <div className="mt-1 text-2xl font-semibold text-white">{value}</div>
      {sub && <div className="mt-1 text-xs text-slate-500">{sub}</div>}
    </div>
  );
}
