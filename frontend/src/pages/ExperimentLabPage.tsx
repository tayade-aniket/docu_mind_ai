import { useState, type FormEvent } from "react";
import { FlaskConical, Play } from "lucide-react";
import { api } from "../services/api";
import type { RetrievalStrategy, SearchResponse } from "../types/api";

const STRATEGIES: Array<{ id: RetrievalStrategy; label: string }> = [
  { id: "bm25", label: "BM25 Only" },
  { id: "dense", label: "Dense Only (BGE-small)" },
  { id: "hybrid", label: "Hybrid RRF (k=60)" },
  { id: "hybrid_rerank", label: "Hybrid + Cross-Encoder" },
];

export function RetrievalLabPage() {
  const [query, setQuery] = useState("Why did INC-2026-0914 exhaust the PgBouncer pool?");
  const [topK, setTopK] = useState(5);
  const [rrfK, setRrfK] = useState(60);
  const [rerankPool, setRerankPool] = useState(20);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [results, setResults] = useState<Record<RetrievalStrategy, SearchResponse> | null>(null);

  async function handleRunAll(e: FormEvent) {
    e.preventDefault();
    if (!query.trim()) return;
    setLoading(true);
    setError(null);
    try {
      const responses = await Promise.all(
        STRATEGIES.map((s) =>
          api.search({
            query: query.trim(),
            strategy: s.id,
            top_k: topK,
            rrf_k: rrfK,
            rerank_top_n: rerankPool,
          })
        )
      );
      const map = {} as Record<RetrievalStrategy, SearchResponse>;
      STRATEGIES.forEach((s, idx) => {
        map[s.id] = responses[idx];
      });
      setResults(map);
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setLoading(false);
    }
  }

  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold text-white flex items-center gap-2">
          <FlaskConical className="h-6 w-6 text-indigo-400" />
          Retrieval Experiment Lab
        </h2>
        <p className="text-sm text-slate-400 mt-1">
          Run the same query across BM25, Dense, Hybrid RRF, and Hybrid + Cross-Encoder side-by-side.
        </p>
      </div>

      <form
        onSubmit={handleRunAll}
        className="rounded-xl border border-slate-800 bg-slate-900/50 p-5 space-y-4"
      >
        <div className="flex flex-col sm:flex-row gap-3">
          <input
            type="text"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            placeholder="Enter a test query..."
            className="flex-1 px-4 py-2.5 rounded-lg bg-slate-950 border border-slate-700 text-sm text-slate-100"
          />
          <button
            type="submit"
            disabled={loading}
            className="inline-flex items-center justify-center gap-2 px-5 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-sm font-medium text-white"
          >
            <Play className="h-4 w-4" />
            {loading ? "Running..." : "Compare Strategies"}
          </button>
        </div>

        <div className="grid grid-cols-1 sm:grid-cols-3 gap-4 text-xs text-slate-300">
          <label className="block">
            <span className="text-slate-400">Top-K: {topK}</span>
            <input
              type="range"
              min={1}
              max={10}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full mt-1"
            />
          </label>
          <label className="block">
            <span className="text-slate-400">RRF Constant k: {rrfK}</span>
            <input
              type="range"
              min={10}
              max={120}
              step={10}
              value={rrfK}
              onChange={(e) => setRrfK(Number(e.target.value))}
              className="w-full mt-1"
            />
          </label>
          <label className="block">
            <span className="text-slate-400">Rerank Pool N: {rerankPool}</span>
            <input
              type="range"
              min={5}
              max={40}
              step={5}
              value={rerankPool}
              onChange={(e) => setRerankPool(Number(e.target.value))}
              className="w-full mt-1"
            />
          </label>
        </div>
      </form>

      {error && (
        <div className="p-3 rounded-lg bg-rose-500/10 border border-rose-500/30 text-sm text-rose-300">
          {error}
        </div>
      )}

      {results ? (
        <div className="grid grid-cols-1 xl:grid-cols-2 gap-4">
          {STRATEGIES.map((s) => {
            const resp = results[s.id];
            return (
              <div
                key={s.id}
                className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-3"
              >
                <div className="flex items-center justify-between border-b border-slate-800 pb-2">
                  <h3 className="font-medium text-white text-sm">{s.label}</h3>
                  <span className="text-xs font-mono text-indigo-300">
                    total: {resp.timings.total_ms.toFixed(1)} ms
                    {resp.timings.rerank_ms > 0 && ` (rerank ${resp.timings.rerank_ms.toFixed(1)} ms)`}
                  </span>
                </div>
                {resp.results.length === 0 ? (
                  <div className="text-xs text-slate-500 py-4 text-center">No results returned.</div>
                ) : (
                  <div className="space-y-2.5">
                    {resp.results.map((r, i) => (
                      <div
                        key={r.chunk_id}
                        className="p-3 rounded-lg bg-slate-950/70 border border-slate-800/80 text-xs space-y-1"
                      >
                        <div className="flex items-center justify-between text-slate-400">
                          <span className="font-medium text-slate-200">
                            #{i + 1} · {r.document_filename} (chunk {r.chunk_index})
                          </span>
                          <span className="font-mono text-emerald-400">
                            score {r.final_score.toFixed(4)}
                          </span>
                        </div>
                        <p className="text-slate-300 line-clamp-3">{r.content}</p>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      ) : (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
          Enter a query above and click &ldquo;Compare Strategies&rdquo; to inspect ranking differences.
        </div>
      )}
    </div>
  );
}
