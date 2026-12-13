import { useState, type FormEvent } from "react";
import { AlertTriangle, FileSearch, Send, ShieldAlert } from "lucide-react";
import { api } from "../services/api";
import type {
  ChatMessageItem,
  CitationItem,
  ConversationSummary,
  DocumentItem,
  RetrievalStrategy,
  RetrievedChunk,
} from "../types/api";

export function ChatPage({
  documents,
  conversations,
  onConversationUpdated,
  onInspectEvidence,
}: {
  documents: DocumentItem[];
  conversations: ConversationSummary[];
  onConversationUpdated: () => void;
  onInspectEvidence: (citations: CitationItem[], chunks: RetrievedChunk[]) => void;
}) {
  const [conversationId, setConversationId] = useState<string | null>(null);
  const [messages, setMessages] = useState<ChatMessageItem[]>([]);
  const [question, setQuestion] = useState("");
  const [strategy, setStrategy] = useState<RetrievalStrategy>("hybrid_rerank");
  const [topK, setTopK] = useState(5);
  const [selectedDocIds, setSelectedDocIds] = useState<string[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [error, setError] = useState<string | null>(null);

  async function loadConversation(id: string) {
    try {
      const conv = await api.getConversation(id);
      setConversationId(conv.id);
      setMessages(conv.messages);
    } catch (err) {
      setError((err as Error).message);
    }
  }

  function toggleDoc(id: string) {
    setSelectedDocIds((prev) =>
      prev.includes(id) ? prev.filter((x) => x !== id) : [...prev, id]
    );
  }

  async function handleAsk(e: FormEvent) {
    e.preventDefault();
    if (!question.trim() || streaming) return;

    const qText = question.trim();
    setQuestion("");
    setError(null);
    setStreaming(true);

    const userMsg: ChatMessageItem = {
      id: `user-${Date.now()}`,
      role: "user",
      content: qText,
    };
    const assistantId = `ast-${Date.now()}`;
    const assistantMsg: ChatMessageItem = {
      id: assistantId,
      role: "assistant",
      content: "",
      retrieval_method: strategy,
      citations: [],
      retrieved_chunks: [],
    };
    setMessages((prev) => [...prev, userMsg, assistantMsg]);

    let retrievedChunks: RetrievedChunk[] = [];

    try {
      await api.streamChat(
        {
          question: qText,
          conversation_id: conversationId,
          strategy,
          top_k: topK,
          document_ids: selectedDocIds.length ? selectedDocIds : undefined,
        },
        {
          onRetrieval: (data) => {
            setConversationId(data.conversation_id);
            retrievedChunks = data.chunks;
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, retrieved_chunks: data.chunks } : m))
            );
          },
          onToken: (tok) => {
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantId ? { ...m, content: m.content + tok } : m))
            );
          },
          onCitations: (data) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      abstained: data.abstained,
                      citations: data.citations,
                      faithfulness_score: data.faithfulness_score,
                    }
                  : m
              )
            );
            onInspectEvidence(data.citations, retrievedChunks);
          },
          onMetrics: (data) => {
            setMessages((prev) =>
              prev.map((m) =>
                m.id === assistantId
                  ? {
                      ...m,
                      latency_ms: data.latency_ms,
                      ttft_ms: data.ttft_ms,
                      input_tokens: data.input_tokens,
                      output_tokens: data.output_tokens,
                      estimated_cost_usd: data.estimated_cost_usd,
                    }
                  : m
              )
            );
          },
        }
      );
      onConversationUpdated();
    } catch (err) {
      setError((err as Error).message);
    } finally {
      setStreaming(false);
    }
  }

  return (
    <div className="grid grid-cols-1 lg:grid-cols-4 gap-5">
      <div className="lg:col-span-1 rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-4 h-fit">
        <div className="flex items-center justify-between">
          <h3 className="text-sm font-medium text-white">Conversations</h3>
          <button
            onClick={() => {
              setConversationId(null);
              setMessages([]);
            }}
            className="text-xs text-indigo-400 hover:text-indigo-300"
          >
            + New
          </button>
        </div>

        <div className="space-y-1 max-h-56 overflow-y-auto">
          {conversations.length === 0 ? (
            <div className="text-xs text-slate-500">No saved conversations yet.</div>
          ) : (
            conversations.map((c) => (
              <button
                key={c.id}
                onClick={() => loadConversation(c.id)}
                className={`w-full text-left px-2.5 py-2 rounded-lg text-xs truncate ${
                  conversationId === c.id
                    ? "bg-indigo-600/20 text-indigo-300"
                    : "text-slate-400 hover:bg-slate-800/60"
                }`}
              >
                {c.title}
              </button>
            ))
          )}
        </div>

        <div className="border-t border-slate-800 pt-3 space-y-3 text-xs">
          <div>
            <label className="block text-slate-400 mb-1">Retrieval Strategy</label>
            <select
              value={strategy}
              onChange={(e) => setStrategy(e.target.value as RetrievalStrategy)}
              className="w-full px-2.5 py-1.5 rounded bg-slate-950 border border-slate-700 text-slate-200"
            >
              <option value="hybrid_rerank">Hybrid RRF + Cross-Encoder</option>
              <option value="hybrid">Hybrid RRF (k=60)</option>
              <option value="dense">Dense Only (BGE-small)</option>
              <option value="bm25">BM25 Only</option>
            </select>
          </div>
          <div>
            <label className="block text-slate-400 mb-1">Top-K Chunks: {topK}</label>
            <input
              type="range"
              min={1}
              max={12}
              value={topK}
              onChange={(e) => setTopK(Number(e.target.value))}
              className="w-full"
            />
          </div>
          <div>
            <div className="text-slate-400 mb-1">Filter Documents (optional)</div>
            <div className="space-y-1 max-h-40 overflow-y-auto">
              {documents.map((d) => (
                <label key={d.id} className="flex items-center gap-2 text-slate-300 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={selectedDocIds.includes(d.id)}
                    onChange={() => toggleDoc(d.id)}
                  />
                  <span className="truncate">{d.filename}</span>
                </label>
              ))}
            </div>
          </div>
        </div>
      </div>

      <div className="lg:col-span-3 flex flex-col rounded-xl border border-slate-800 bg-slate-900/50 min-h-[600px]">
        <div className="flex-1 p-5 space-y-4 overflow-y-auto">
          {messages.length === 0 ? (
            <div className="h-full flex flex-col items-center justify-center text-center py-16 text-slate-400">
              <p className="text-sm font-medium text-slate-300">
                Ask grounded questions across your uploaded documents
              </p>
              <p className="text-xs text-slate-500 mt-1 max-w-md">
                Try an in-corpus question like &ldquo;Why did INC-2026-0914 exhaust PgBouncer?&rdquo; or an out-of-corpus question to verify abstention.
              </p>
            </div>
          ) : (
            messages.map((msg) => (
              <div
                key={msg.id}
                className={`rounded-xl p-4 ${
                  msg.role === "user"
                    ? "bg-indigo-600/15 border border-indigo-500/25 ml-10"
                    : "bg-slate-950/70 border border-slate-800 mr-6"
                }`}
              >
                <div className="flex items-center justify-between text-xs text-slate-400 mb-1.5">
                  <span className="font-medium uppercase">{msg.role}</span>
                  {msg.role === "assistant" && msg.latency_ms !== undefined && (
                    <span className="font-mono">
                      {msg.retrieval_method} · {msg.latency_ms?.toFixed(0)} ms ·{" "}
                      {(msg.input_tokens || 0) + (msg.output_tokens || 0)} tok · $
                      {(msg.estimated_cost_usd || 0).toFixed(5)}
                    </span>
                  )}
                </div>

                {msg.abstained && (
                  <div className="mb-2 inline-flex items-center gap-1.5 px-2.5 py-1 rounded bg-amber-500/15 text-amber-300 text-xs">
                    <AlertTriangle className="h-3.5 w-3.5" />
                    Controlled Abstention (Insufficient Supporting Evidence)
                  </div>
                )}

                <p className="text-sm text-slate-100 whitespace-pre-wrap leading-relaxed">
                  {msg.content || (streaming ? "..." : "")}
                </p>

                {msg.retrieved_chunks?.some((c) => c.prompt_injection_flagged) && (
                  <div className="mt-2 inline-flex items-center gap-1.5 px-2 py-1 rounded bg-rose-500/15 text-rose-300 text-xs">
                    <ShieldAlert className="h-3.5 w-3.5" />
                    Prompt-injection pattern detected &amp; sandboxed in retrieved chunk
                  </div>
                )}

                {msg.citations && msg.citations.length > 0 && (
                  <div className="mt-3 pt-3 border-t border-slate-800 space-y-2">
                    <div className="flex items-center justify-between text-xs text-slate-400">
                      <span>
                        Verified Citations ({msg.citations.length}) · Faithfulness:{" "}
                        {((msg.faithfulness_score ?? 1) * 100).toFixed(0)}%
                      </span>
                      <button
                        onClick={() =>
                          onInspectEvidence(msg.citations || [], msg.retrieved_chunks || [])
                        }
                        className="text-indigo-400 hover:text-indigo-300 inline-flex items-center gap-1"
                      >
                        <FileSearch className="h-3.5 w-3.5" /> Inspect Context
                      </button>
                    </div>
                    <div className="flex flex-wrap gap-2">
                      {msg.citations.map((cit) => (
                        <button
                          key={cit.citation_index}
                          onClick={() =>
                            onInspectEvidence(msg.citations || [], msg.retrieved_chunks || [])
                          }
                          className="text-left px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-700 hover:border-indigo-500/50 text-xs"
                        >
                          <span className="text-indigo-300 font-mono mr-1">
                            [C{cit.citation_index}]
                          </span>
                          <span className="text-slate-200">{cit.document_filename}</span>
                          {cit.page_number !== null && (
                            <span className="text-slate-500"> · p.{cit.page_number}</span>
                          )}
                        </button>
                      ))}
                    </div>
                  </div>
                )}
              </div>
            ))
          )}
        </div>

        {error && (
          <div className="mx-5 mb-2 p-2.5 rounded-lg bg-rose-500/10 border border-rose-500/30 text-xs text-rose-300">
            {error}
          </div>
        )}

        <form onSubmit={handleAsk} className="p-4 border-t border-slate-800 flex gap-2">
          <input
            type="text"
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask a question grounded in your documents..."
            className="flex-1 px-4 py-2.5 rounded-lg bg-slate-950 border border-slate-700 text-sm text-slate-100 placeholder:text-slate-500"
          />
          <button
            type="submit"
            disabled={streaming || !question.trim()}
            className="inline-flex items-center gap-2 px-4 py-2.5 rounded-lg bg-indigo-600 hover:bg-indigo-500 disabled:opacity-50 text-sm font-medium text-white"
          >
            <Send className="h-4 w-4" />
            {streaming ? "Streaming..." : "Send"}
          </button>
        </form>
      </div>
    </div>
  );
}

export function CitationsViewerPage({
  citations,
  chunks,
}: {
  citations: CitationItem[];
  chunks: RetrievedChunk[];
}) {
  return (
    <div className="space-y-6">
      <div>
        <h2 className="text-2xl font-semibold text-white">Source &amp; Citation Viewer</h2>
        <p className="text-sm text-slate-400">
          Inspect verified inline citations alongside full stage-by-stage retrieval scores.
        </p>
      </div>

      {chunks.length === 0 && citations.length === 0 ? (
        <div className="rounded-xl border border-dashed border-slate-800 p-10 text-center text-sm text-slate-400">
          Ask a question in AI Chat and click &ldquo;Inspect Context&rdquo; or any citation pill to inspect evidence here.
        </div>
      ) : (
        <div className="space-y-4">
          {citations.length > 0 && (
            <div className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-3">
              <h3 className="text-sm font-medium text-white">Verified Citations</h3>
              <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
                {citations.map((c) => (
                  <div
                    key={c.citation_index}
                    className="p-3 rounded-lg bg-slate-950/70 border border-slate-800 text-xs space-y-1"
                  >
                    <div className="flex justify-between">
                      <span className="font-mono text-indigo-300">
                        [C{c.citation_index}] {c.document_filename}
                      </span>
                      <span className="text-emerald-400">
                        {c.verified ? "Verified" : "Unverified"} · score {c.score.toFixed(3)}
                      </span>
                    </div>
                    <p className="text-slate-300 leading-relaxed">{c.snippet}</p>
                  </div>
                ))}
              </div>
            </div>
          )}

          <div className="space-y-3">
            <h3 className="text-sm font-medium text-white">Retrieved Candidate Chunks</h3>
            {chunks.map((ch, idx) => (
              <div
                key={ch.chunk_id}
                className="rounded-xl border border-slate-800 bg-slate-900/50 p-4 space-y-2"
              >
                <div className="flex flex-wrap items-center justify-between gap-2 text-xs">
                  <div className="font-medium text-slate-200">
                    <span className="text-indigo-400 font-mono mr-2">[C{idx + 1}]</span>
                    {ch.document_filename}
                    {ch.page_number !== null && ` · Page ${ch.page_number}`}
                    {ch.section_heading && ` · ${ch.section_heading}`}
                  </div>
                  <div className="flex flex-wrap gap-2 font-mono text-[11px] text-slate-400">
                    {ch.bm25_score !== null && (
                      <span className="px-2 py-0.5 rounded bg-slate-800">
                        BM25 #{ch.bm25_rank} ({ch.bm25_score.toFixed(2)})
                      </span>
                    )}
                    {ch.dense_score !== null && (
                      <span className="px-2 py-0.5 rounded bg-slate-800">
                        Dense #{ch.dense_rank} ({ch.dense_score.toFixed(3)})
                      </span>
                    )}
                    {ch.rrf_score !== null && (
                      <span className="px-2 py-0.5 rounded bg-slate-800">
                        RRF {ch.rrf_score.toFixed(4)}
                      </span>
                    )}
                    {ch.rerank_score !== null && (
                      <span className="px-2 py-0.5 rounded bg-indigo-500/20 text-indigo-300">
                        Rerank {ch.rerank_score.toFixed(3)}
                      </span>
                    )}
                  </div>
                </div>
                <p className="text-sm text-slate-300 whitespace-pre-wrap">{ch.content}</p>
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}
