import type {
  CitationItem,
  ConversationSummary,
  DocumentDetail,
  DocumentItem,
  EvaluationRunItem,
  PublishedReportsResponse,
  ReadinessInfo,
  RetrievalStrategy,
  RetrievedChunk,
  SearchResponse,
  SystemStats,
} from "../types/api";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api/v1").replace(/\/$/, "");
const ROOT_BASE = API_BASE.replace(/\/api\/v1$/, "");

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let msg = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      msg = body?.error?.message || body?.detail || msg;
    } catch {
      // ignore non-json error body
    }
    throw new Error(msg);
  }
  if (res.status === 204) {
    return undefined as T;
  }
  return res.json() as Promise<T>;
}

export const api = {
  getReadiness: () => requestJson<ReadinessInfo>(`${ROOT_BASE}/ready`),
  getSystemStats: () => requestJson<SystemStats>(`${API_BASE}/system/stats`),

  listDocuments: (status?: string) => {
    const qs = status ? `?status=${encodeURIComponent(status)}` : "";
    return requestJson<{ items: DocumentItem[]; total: number }>(`${API_BASE}/documents${qs}`);
  },
  getDocument: (id: string) => requestJson<DocumentDetail>(`${API_BASE}/documents/${id}`),
  deleteDocument: (id: string) =>
    requestJson<void>(`${API_BASE}/documents/${id}`, { method: "DELETE" }),
  reindexDocument: (
    id: string,
    payload: { chunk_size: number; chunk_overlap: number; chunking_strategy: string }
  ) =>
    requestJson<DocumentItem>(`${API_BASE}/documents/${id}/reindex`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  uploadDocument: (
    file: File,
    opts: { chunkSize: number; chunkOverlap: number; strategy: string },
    onProgress?: (pct: number) => void
  ): Promise<DocumentItem> =>
    new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", `${API_BASE}/documents/upload`);
      xhr.upload.onprogress = (ev) => {
        if (ev.lengthComputable && onProgress) {
          onProgress(Math.round((ev.loaded / ev.total) * 100));
        }
      };
      xhr.onload = () => {
        if (xhr.status >= 200 && xhr.status < 300) {
          resolve(JSON.parse(xhr.responseText) as DocumentItem);
        } else {
          try {
            const err = JSON.parse(xhr.responseText);
            reject(new Error(err?.error?.message || err?.detail || `Upload failed (${xhr.status})`));
          } catch {
            reject(new Error(`Upload failed (${xhr.status})`));
          }
        }
      };
      xhr.onerror = () => reject(new Error("Network error during upload"));

      const form = new FormData();
      form.append("file", file);
      form.append("chunk_size", String(opts.chunkSize));
      form.append("chunk_overlap", String(opts.chunkOverlap));
      form.append("chunking_strategy", opts.strategy);
      xhr.send(form);
    }),

  search: (payload: {
    query: string;
    strategy: RetrievalStrategy;
    top_k: number;
    rrf_k?: number;
    rerank_top_n?: number;
    document_ids?: string[];
  }) =>
    requestJson<SearchResponse>(`${API_BASE}/search`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  listConversations: () => requestJson<ConversationSummary[]>(`${API_BASE}/conversations`),
  getConversation: (id: string) =>
    requestJson<ConversationSummary>(`${API_BASE}/conversations/${id}`),

  streamChat: async (
    payload: {
      question: string;
      conversation_id?: string | null;
      strategy: RetrievalStrategy;
      top_k: number;
      document_ids?: string[];
    },
    handlers: {
      onRetrieval: (data: { conversation_id: string; chunks: RetrievedChunk[] }) => void;
      onToken: (token: string) => void;
      onCitations: (data: {
        abstained: boolean;
        abstention_reason: string | null;
        citations: CitationItem[];
        faithfulness_score: number;
      }) => void;
      onMetrics: (data: {
        conversation_id: string;
        message_id: string;
        input_tokens: number;
        output_tokens: number;
        estimated_cost_usd: number;
        latency_ms: number;
        ttft_ms: number | null;
      }) => void;
    }
  ): Promise<void> => {
    const res = await fetch(`${API_BASE}/chat/stream`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok || !res.body) {
      throw new Error(`Streaming chat failed (${res.status})`);
    }

    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const blocks = buffer.split("\n\n");
      buffer = blocks.pop() || "";

      for (const block of blocks) {
        let eventName = "message";
        let dataLine = "";
        for (const line of block.split("\n")) {
          if (line.startsWith("event:")) {
            eventName = line.slice(6).trim();
          } else if (line.startsWith("data:")) {
            dataLine += line.slice(5).trim();
          }
        }
        if (!dataLine) continue;
        const parsed = JSON.parse(dataLine);
        if (eventName === "retrieval") handlers.onRetrieval(parsed);
        else if (eventName === "token") handlers.onToken(parsed.content || "");
        else if (eventName === "citations") handlers.onCitations(parsed);
        else if (eventName === "metrics") handlers.onMetrics(parsed);
      }
    }
  },

  triggerEvaluation: (payload: {
    name: string;
    strategy: RetrievalStrategy;
    top_k: number;
    split: "dev" | "test" | "all";
  }) =>
    requestJson<EvaluationRunItem>(`${API_BASE}/evaluation/run`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  listEvaluationRuns: () => requestJson<EvaluationRunItem[]>(`${API_BASE}/evaluation/runs`),
  compareEvaluationRuns: () =>
    requestJson<{
      baseline_id: string | null;
      runs: EvaluationRunItem[];
      comparison_rows: Array<Record<string, unknown>>;
    }>(`${API_BASE}/evaluation/compare`),
  getPublishedReports: () =>
    requestJson<PublishedReportsResponse>(`${API_BASE}/evaluation/published-reports`),
};
