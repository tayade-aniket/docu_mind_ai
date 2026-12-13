import { ArrowRight, BarChart3, FileText, MessageSquare, UploadCloud } from "lucide-react";
import { MetricCard, type NavTab } from "../components/Layout";
import type { PublishedReportsResponse, SystemStats } from "../types/api";

interface DashboardProps {
  stats: SystemStats | null;
  published: PublishedReportsResponse | null;
  onNavigate: (tab: NavTab) => void;
}

export function DashboardPage({ stats, published, onNavigate }: DashboardProps) {
  const bestExp = published?.experiments?.find(
    (e) => e.experiment === "Exp4_Hybrid_RRF_CrossEncoder"
  );

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div>
          <h2 className="text-2xl font-semibold text-white">Platform Overview</h2>
          <p className="text-sm text-slate-400 mt-1">
            Evaluation-driven Hybrid RAG: BM25 + BGE Dense + Reciprocal Rank Fusion + Cross-Encoder Reranking.
          </p>
        </div>
        <div className="flex gap-2">
          <button
            onClick={() => onNavigate("upload")}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-sm text-slate-200"
          >
            <UploadCloud className="h-4 w-4" />
            Upload Docs
          </button>
          <button
            onClick={() => onNavigate("chat")}
            className="inline-flex items-center gap-2 px-3.5 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-sm text-white font-medium"
          >
            <MessageSquare className="h-4 w-4" />
            Ask DocuMind
          </button>
        </div>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="Indexed Documents"
          value={stats ? stats.documents_ready : "—"}
          sub={
            stats
              ? `${stats.documents_total} total · ${stats.documents_failed} failed`
              : "Waiting for backend"
          }
        />
        <MetricCard
          label="Vector & BM25 Chunks"
          value={stats ? stats.chunks_total : "—"}
          sub="Chunked with metadata & SHA-256 hash"
        />
        <MetricCard
          label="Measured Queries"
          value={stats ? stats.queries_total : "—"}
          sub={
            stats && stats.queries_total > 0
              ? `p95: ${stats.latency.p95_ms} ms · Refusal: ${(stats.abstention_rate * 100).toFixed(1)}%`
              : "No queries executed yet"
          }
        />
        <MetricCard
          label="Estimated API Cost"
          value={stats ? `$${stats.total_estimated_cost_usd.toFixed(4)}` : "—"}
          sub={
            stats
              ? `${stats.total_input_tokens + stats.total_output_tokens} total tokens`
              : "Tracked per query"
          }
        />
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-medium text-white flex items-center gap-2">
              <BarChart3 className="h-4 w-4 text-indigo-400" />
              Latest Published Benchmark (Hybrid + Rerank)
            </h3>
            <button
              onClick={() => onNavigate("compare")}
              className="text-xs text-indigo-400 hover:text-indigo-300 inline-flex items-center gap-1"
            >
              View all 8 experiments <ArrowRight className="h-3 w-3" />
            </button>
          </div>
          {bestExp ? (
            <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 text-sm">
              <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <div className="text-xs text-slate-400">Recall@5</div>
                <div className="text-lg font-semibold text-emerald-400">
                  {((bestExp.retrieval["recall@5"] ?? 0) * 100).toFixed(1)}%
                </div>
              </div>
              <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <div className="text-xs text-slate-400">MRR@10</div>
                <div className="text-lg font-semibold text-indigo-300">
                  {(bestExp.retrieval["mrr@10"] ?? 0).toFixed(3)}
                </div>
              </div>
              <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <div className="text-xs text-slate-400">nDCG@10</div>
                <div className="text-lg font-semibold text-indigo-300">
                  {(bestExp.retrieval["ndcg@10"] ?? 0).toFixed(3)}
                </div>
              </div>
              <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <div className="text-xs text-slate-400">Faithfulness</div>
                <div className="text-lg font-semibold text-slate-100">
                  {((bestExp.generation["faithfulness"] ?? 0) * 100).toFixed(1)}%
                </div>
              </div>
              <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <div className="text-xs text-slate-400">Correct Refusal</div>
                <div className="text-lg font-semibold text-slate-100">
                  {((bestExp.reliability["correct_refusal_rate"] ?? 0) * 100).toFixed(1)}%
                </div>
              </div>
              <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
                <div className="text-xs text-slate-400">p95 Latency</div>
                <div className="text-lg font-semibold text-amber-300">
                  {bestExp.latency["p95_ms"]?.toFixed(1)} ms
                </div>
              </div>
            </div>
          ) : (
            <div className="rounded-lg border border-dashed border-slate-800 p-6 text-center text-sm text-slate-400">
              No published benchmark report found yet. Run{" "}
              <code className="text-slate-200">python evaluation/benchmarks/run_benchmarks.py</code>{" "}
              or trigger an evaluation run.
            </div>
          )}
        </div>

        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-4">
          <div className="flex items-center justify-between">
            <h3 className="font-medium text-white flex items-center gap-2">
              <FileText className="h-4 w-4 text-indigo-400" />
              Quick Workflows
            </h3>
          </div>
          <div className="space-y-2.5 text-sm">
            <button
              onClick={() => onNavigate("lab")}
              className="w-full text-left p-3 rounded-lg border border-slate-800 hover:border-indigo-500/40 bg-slate-950/50 flex items-center justify-between"
            >
              <div>
                <div className="font-medium text-slate-200">Retrieval Experiment Lab</div>
                <div className="text-xs text-slate-400">
                  Compare BM25 vs Dense vs RRF Hybrid vs Cross-Encoder live on one query.
                </div>
              </div>
              <ArrowRight className="h-4 w-4 text-slate-500" />
            </button>
            <button
              onClick={() => onNavigate("documents")}
              className="w-full text-left p-3 rounded-lg border border-slate-800 hover:border-indigo-500/40 bg-slate-950/50 flex items-center justify-between"
            >
              <div>
                <div className="font-medium text-slate-200">Inspect Document Chunks</div>
                <div className="text-xs text-slate-400">
                  Review extracted page numbers, section headings, and chunk boundaries.
                </div>
              </div>
              <ArrowRight className="h-4 w-4 text-slate-500" />
            </button>
            <button
              onClick={() => onNavigate("evaluation")}
              className="w-full text-left p-3 rounded-lg border border-slate-800 hover:border-indigo-500/40 bg-slate-950/50 flex items-center justify-between"
            >
              <div>
                <div className="font-medium text-slate-200">Run Benchmark & Failure Analysis</div>
                <div className="text-xs text-slate-400">
                  Execute 120-question evaluation and inspect categorized failures.
                </div>
              </div>
              <ArrowRight className="h-4 w-4 text-slate-500" />
            </button>
          </div>
        </div>
      </div>
    </div>
  );
}
