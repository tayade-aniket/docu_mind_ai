import { useState, type FormEvent } from "react";
import { Play, RefreshCw } from "lucide-react";
import { MetricCard } from "../components/Layout";
import { api } from "../services/api";
import type {
  EvaluationRunItem,
  PublishedReportsResponse,
  ReadinessInfo,
  RetrievalStrategy,
  SystemStats,
} from "../types/api";

export function EvaluationDashboardPage({
  runs,
  published,
  onRefreshRuns,
}: {
  runs: EvaluationRunItem[];
  published: PublishedReportsResponse | null;
  onRefreshRuns: () => void;
}) {
  const [name, setName] = useState("Live_Hybrid_Rerank");
  const [strategy, setStrategy] = useState<RetrievalStrategy>("hybrid_rerank");
  const [split, setSplit] = useState<"dev" | "test" | "all">("dev");
  const [topK, setTopK] = useState(5);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const latestLive = runs.find((r) => r.status === "completed");
  const activeRet =
    latestLive?.metrics.retrieval ||
    published?.experiments?.find((e) => e.experiment === "Exp4_Hybrid_RRF_CrossEncoder")?.retrieval;
  const activeGen =
    latestLive?.metrics.generation ||
    published?.experiments?.find((e) => e.experiment === "Exp4_Hybrid_RRF_CrossEncoder")?.generation;
  const activeRel =
    latestLive?.metrics.reliability ||
    published?.experiments?.find((e) => e.experiment === "Exp4_Hybrid_RRF_CrossEncoder")?.reliability;
  const failures =
    (latestLive?.failure_summary?.examples as Array<Record<string, string>> | undefined) ||
    published?.failure_analysis ||
    [];

  async function handleTrigger(e: FormEvent) {
    e.preventDefault();
    setSubmitting(true);
    setError(null);
    try {
      await api.triggerEvaluation({ name, strategy, top_k: topK, split });
      onRefreshRuns();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold text-white">Evaluation Dashboard</h2>
          <p className="text-sm text-slate-400">
            120-question benchmark across Factual, Conceptual, Multi-hop, Technical, Ambiguous, and Unanswerable queries.
          </p>
        </div>
        <button
          onClick={onRefreshRuns}
          className="inline-flex items-center gap-2 px-3 py-2 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs text-slate-200"
        >
          <RefreshCw className="h-3.5 w-3.5" /> Refresh Runs
        </button>
      </div>

      <form
        onSubmit={handleTrigger}
        className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 grid grid-cols-1 sm:grid-cols-5 gap-3 items-end text-sm"
      >
        <div>
          <label className="block text-xs text-slate-400 mb-1">Run Name</label>
          <input
            value={name}
            onChange={(e) => setName(e.target.value)}
            className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-slate-100"
          />
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Strategy</label>
          <select
            value={strategy}
            onChange={(e) => setStrategy(e.target.value as RetrievalStrategy)}
            className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-slate-100"
          >
            <option value="bm25">BM25 Only</option>
            <option value="dense">Dense Only</option>
            <option value="hybrid">Hybrid RRF</option>
            <option value="hybrid_rerank">Hybrid + Cross-Encoder</option>
          </select>
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Dataset Split</label>
          <select
            value={split}
            onChange={(e) => setSplit(e.target.value as "dev" | "test" | "all")}
            className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-slate-100"
          >
            <option value="dev">Dev (40q)</option>
            <option value="test">Test (80q)</option>
            <option value="all">Full (120q)</option>
          </select>
        </div>
        <div>
          <label className="block text-xs text-slate-400 mb-1">Top-K</label>
          <input
            type="number"
            min={1}
            max={20}
            value={topK}
            onChange={(e) => setTopK(Number(e.target.value))}
            className="w-full px-3 py-2 rounded-lg bg-slate-950 border border-slate-700 text-slate-100"
          />
        </div>
        <button
          type="submit"
          disabled={submitting}
          className="inline-flex items-center justify-center gap-2 px-4 py-2 rounded-lg bg-indigo-600 hover:bg-indigo-500 text-white font-medium disabled:opacity-50"
        >
          <Play className="h-4 w-4" /> {submitting ? "Starting..." : "Run Eval"}
        </button>
      </form>

      {error && (
        <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">
          {error}
        </div>
      )}

      {activeRet ? (
        <div className="grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-6 gap-4">
          <MetricCard label="Recall@5" value={`${((activeRet["recall@5"] ?? 0) * 100).toFixed(1)}%`} />
          <MetricCard label="Hit Rate@5" value={`${((activeRet["hit_rate@5"] ?? 0) * 100).toFixed(1)}%`} />
          <MetricCard label="MRR@10" value={(activeRet["mrr@10"] ?? 0).toFixed(3)} />
          <MetricCard label="nDCG@10" value={(activeRet["ndcg@10"] ?? 0).toFixed(3)} />
          <MetricCard
            label="Faithfulness"
            value={`${((activeGen?.["faithfulness"] ?? 0) * 100).toFixed(1)}%`}
          />
          <MetricCard
            label="Correct Refusal"
            value={`${((activeRel?.["correct_refusal_rate"] ?? 0) * 100).toFixed(1)}%`}
          />
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-slate-800 p-8 text-center text-sm text-slate-400">
          No evaluation metrics recorded yet. Seed documents and click &ldquo;Run Eval&rdquo; above.
        </div>
      )}

      {runs.length > 0 && (
        <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
          <h3 className="text-sm font-medium text-white">Recent Database Evaluation Runs</h3>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Name</th>
                  <th className="py-2 pr-4">Status</th>
                  <th className="py-2 pr-4">Strategy</th>
                  <th className="py-2 pr-4">Recall@5</th>
                  <th className="py-2 pr-4">MRR@10</th>
                  <th className="py-2 pr-4">p95 (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {runs.map((r) => (
                  <tr key={r.id}>
                    <td className="py-2 pr-4 font-medium text-slate-200">{r.name}</td>
                    <td className="py-2 pr-4">{r.status}</td>
                    <td className="py-2 pr-4 font-mono">{String(r.config.strategy || "—")}</td>
                    <td className="py-2 pr-4">
                      {r.metrics.retrieval?.["recall@5"] !== undefined
                        ? r.metrics.retrieval["recall@5"].toFixed(3)
                        : "—"}
                    </td>
                    <td className="py-2 pr-4">
                      {r.metrics.retrieval?.["mrr@10"] !== undefined
                        ? r.metrics.retrieval["mrr@10"].toFixed(3)
                        : "—"}
                    </td>
                    <td className="py-2 pr-4">{r.latency_stats.p95_ms ?? "—"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}

      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
        <h3 className="text-sm font-medium text-white">
          Recorded Failure Analysis ({failures.length} representative cases)
        </h3>
        {failures.length === 0 ? (
          <div className="text-xs text-slate-500">No failures recorded yet.</div>
        ) : (
          <div className="space-y-2.5 max-h-96 overflow-y-auto">
            {failures.map((f, idx) => (
              <div
                key={idx}
                className="p-3 rounded-lg bg-slate-950/70 border border-slate-800 text-xs space-y-1"
              >
                <div className="flex flex-wrap justify-between gap-2">
                  <span className="font-medium text-slate-200">
                    {f.question_id} ({f.category}): {f.question}
                  </span>
                  <span className="px-2 py-0.5 rounded bg-rose-500/15 text-rose-300 font-mono">
                    {f.failure_category}
                  </span>
                </div>
                <div className="text-slate-400">
                  <strong className="text-slate-300">Root cause:</strong> {f.root_cause}
                </div>
                <div className="text-indigo-300">
                  <strong>Next experiment:</strong> {f.suggested_improvement}
                </div>
              </div>
            ))}
          </div>
        )}
      </div>
    </div>
  );
}

export function ExperimentComparisonPage({
  published,
}: {
  published: PublishedReportsResponse | null;
}) {
  const exps = published?.experiments || [];
  const baseline = exps.find((e) => e.experiment === "Exp1_BM25_Baseline");
  const baseR5 = baseline?.retrieval["recall@5"] ?? 0;

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold text-white">Experiment Comparison &amp; Ablations</h2>
        <p className="text-sm text-slate-400">
          Reproducible results across all 8 experiments on the identical evaluation dataset ({published?.split || "all"} split).
        </p>
      </div>

      {exps.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
          No published experiment report found in <code className="text-slate-200">evaluation/reports/benchmark_summary.json</code>.
        </div>
      ) : (
        <>
          <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-3">
            <h3 className="text-sm font-medium text-white">Recall@5 Across Experiments</h3>
            <div className="space-y-2.5">
              {exps.map((e) => {
                const r5 = e.retrieval["recall@5"] ?? 0;
                const pct = Math.min(100, Math.round(r5 * 100));
                return (
                  <div key={e.experiment} className="space-y-1 text-xs">
                    <div className="flex justify-between text-slate-300">
                      <span className="font-mono">{e.experiment}</span>
                      <span>
                        {(r5 * 100).toFixed(1)}% (MRR {(e.retrieval["mrr@10"] ?? 0).toFixed(3)})
                      </span>
                    </div>
                    <div className="h-2.5 rounded-full bg-slate-800 overflow-hidden">
                      <div
                        className="h-full bg-indigo-500 rounded-full"
                        style={{ width: `${pct}%` }}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          <div className="overflow-x-auto rounded-xl border border-slate-800 bg-slate-900/50">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400 uppercase">
                <tr>
                  <th className="px-4 py-3">Experiment</th>
                  <th className="px-4 py-3">Strategy</th>
                  <th className="px-4 py-3">Chunk / TopK</th>
                  <th className="px-4 py-3">Recall@5</th>
                  <th className="px-4 py-3">Delta</th>
                  <th className="px-4 py-3">MRR@10</th>
                  <th className="px-4 py-3">nDCG@10</th>
                  <th className="px-4 py-3">Faithful</th>
                  <th className="px-4 py-3">Refusal</th>
                  <th className="px-4 py-3">p95 (ms)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {exps.map((e) => {
                  const r5 = e.retrieval["recall@5"] ?? 0;
                  const delta = r5 - baseR5;
                  return (
                    <tr key={e.experiment} className="hover:bg-slate-800/30">
                      <td className="px-4 py-2.5 font-mono text-slate-200">{e.experiment}</td>
                      <td className="px-4 py-2.5 text-slate-300">{String(e.config.strategy)}</td>
                      <td className="px-4 py-2.5 text-slate-400">
                        {String(e.config.chunk_size)}t / k={String(e.config.top_k)}
                      </td>
                      <td className="px-4 py-2.5 font-medium text-emerald-400">
                        {(r5 * 100).toFixed(1)}%
                      </td>
                      <td
                        className={`px-4 py-2.5 font-mono ${
                          delta >= 0 ? "text-emerald-400" : "text-rose-400"
                        }`}
                      >
                        {delta >= 0 ? "+" : ""}
                        {(delta * 100).toFixed(1)}%
                      </td>
                      <td className="px-4 py-2.5">{(e.retrieval["mrr@10"] ?? 0).toFixed(3)}</td>
                      <td className="px-4 py-2.5">{(e.retrieval["ndcg@10"] ?? 0).toFixed(3)}</td>
                      <td className="px-4 py-2.5">
                        {((e.generation["faithfulness"] ?? 0) * 100).toFixed(1)}%
                      </td>
                      <td className="px-4 py-2.5">
                        {((e.reliability["correct_refusal_rate"] ?? 0) * 100).toFixed(1)}%
                      </td>
                      <td className="px-4 py-2.5 font-mono">{e.latency["p95_ms"]?.toFixed(1)}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </>
      )}
    </div>
  );
}

export function SystemPerformancePage({
  stats,
  readiness,
}: {
  stats: SystemStats | null;
  readiness: ReadinessInfo | null;
}) {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold text-white">System Performance &amp; Cost</h2>
        <p className="text-sm text-slate-400">
          Live latency percentiles, stage timings, model readiness, and token cost tracking.
        </p>
      </div>

      <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-4">
        <MetricCard
          label="p50 Latency"
          value={stats && stats.queries_total > 0 ? `${stats.latency.p50_ms} ms` : "—"}
          sub="Median end-to-end query time"
        />
        <MetricCard
          label="p95 Latency"
          value={stats && stats.queries_total > 0 ? `${stats.latency.p95_ms} ms` : "—"}
          sub="95th percentile end-to-end"
        />
        <MetricCard
          label="Avg Rerank Overhead"
          value={stats && stats.queries_total > 0 ? `${stats.latency.avg_rerank_ms} ms` : "—"}
          sub={`Avg embed: ${stats?.latency.avg_embedding_ms ?? 0} ms`}
        />
        <MetricCard
          label="Total Tokens / Cost"
          value={stats ? `${stats.total_input_tokens + stats.total_output_tokens}` : "—"}
          sub={stats ? `$${stats.total_estimated_cost_usd.toFixed(5)} USD` : ""}
        />
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-3">
        <h3 className="text-sm font-medium text-white">Model &amp; Infrastructure Readiness</h3>
        {readiness ? (
          <div className="grid grid-cols-1 sm:grid-cols-2 lg:grid-cols-4 gap-3 text-xs">
            <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800">
              <div className="text-slate-400">Database</div>
              <div className="text-emerald-400 font-medium mt-1">{readiness.database}</div>
            </div>
            <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800">
              <div className="text-slate-400">Embedding Model</div>
              <div className="text-slate-200 font-mono mt-1 truncate">{readiness.embedding_model}</div>
              <div className="text-slate-500 mt-0.5">
                {readiness.embedding_loaded ? "Warm in memory" : "Lazy-load on first query"}
              </div>
            </div>
            <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800">
              <div className="text-slate-400">Cross-Encoder</div>
              <div className="text-slate-200 font-mono mt-1 truncate">{readiness.reranker_model}</div>
              <div className="text-slate-500 mt-0.5">
                {readiness.reranker_loaded ? "Warm in memory" : "Lazy-load on first query"}
              </div>
            </div>
            <div className="p-3 rounded-lg bg-slate-950/70 border border-slate-800">
              <div className="text-slate-400">LLM Provider</div>
              <div className="text-indigo-300 font-mono mt-1">{readiness.llm_provider}</div>
            </div>
          </div>
        ) : (
          <div className="text-xs text-slate-500">Backend unreachable.</div>
        )}
      </div>

      <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-3">
        <h3 className="text-sm font-medium text-white">Recent Query Telemetry</h3>
        {!stats || stats.recent_queries.length === 0 ? (
          <div className="text-xs text-slate-500">
            No live API queries logged yet. Run searches or chat queries to populate telemetry.
          </div>
        ) : (
          <div className="overflow-x-auto">
            <table className="w-full text-left text-xs">
              <thead className="border-b border-slate-800 text-slate-400">
                <tr>
                  <th className="py-2 pr-4">Query</th>
                  <th className="py-2 pr-4">Strategy</th>
                  <th className="py-2 pr-4">Latency</th>
                  <th className="py-2 pr-4">Tokens</th>
                  <th className="py-2 pr-4">Abstained</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-slate-800/70">
                {stats.recent_queries.map((q) => (
                  <tr key={q.request_id + q.created_at}>
                    <td className="py-2 pr-4 max-w-sm truncate text-slate-200">{q.query_text}</td>
                    <td className="py-2 pr-4 font-mono">{q.retrieval_method}</td>
                    <td className="py-2 pr-4 font-mono">{q.total_ms.toFixed(1)} ms</td>
                    <td className="py-2 pr-4 font-mono">{q.input_tokens + q.output_tokens}</td>
                    <td className="py-2 pr-4">{q.abstained ? "Yes" : "No"}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  );
}
