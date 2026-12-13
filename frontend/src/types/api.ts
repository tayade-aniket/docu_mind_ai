export type RetrievalStrategy = "bm25" | "dense" | "hybrid" | "hybrid_rerank";

export interface DocumentItem {
  id: string;
  filename: string;
  file_type: string;
  file_size_bytes: number;
  content_hash: string;
  status: string;
  error_message: string | null;
  title: string | null;
  page_count: number;
  chunk_count: number;
  char_count: number;
  chunk_size: number;
  chunk_overlap: number;
  chunking_strategy: string;
  embedding_model: string | null;
  metadata: Record<string, unknown>;
  created_at: string;
  updated_at: string;
}

export interface DocumentChunkItem {
  id: string;
  document_id: string;
  chunk_index: number;
  content: string;
  content_hash: string;
  page_number: number | null;
  section_heading: string | null;
  token_count: number;
  char_count: number;
  embedding_model: string | null;
}

export interface DocumentDetail extends DocumentItem {
  chunks: DocumentChunkItem[];
}

export interface RetrievedChunk {
  chunk_id: string;
  document_id: string;
  document_filename: string;
  chunk_index: number;
  content: string;
  page_number: number | null;
  section_heading: string | null;
  bm25_score: number | null;
  bm25_rank: number | null;
  dense_score: number | null;
  dense_rank: number | null;
  rrf_score: number | null;
  rerank_score: number | null;
  final_score: number;
  prompt_injection_flagged: boolean;
}

export interface SearchTimings {
  embedding_ms: number;
  bm25_ms: number;
  dense_ms: number;
  fusion_ms: number;
  rerank_ms: number;
  total_ms: number;
}

export interface SearchResponse {
  query: string;
  strategy: RetrievalStrategy;
  results: RetrievedChunk[];
  timings: SearchTimings;
}

export interface CitationItem {
  citation_index: number;
  chunk_id: string;
  document_id: string;
  document_filename: string;
  page_number: number | null;
  section_heading: string | null;
  snippet: string;
  verified: boolean;
  score: number;
}

export interface ChatMessageItem {
  id: string;
  role: "user" | "assistant";
  content: string;
  retrieval_method?: string | null;
  abstained?: boolean;
  citations?: CitationItem[];
  retrieved_chunks?: RetrievedChunk[];
  faithfulness_score?: number;
  latency_ms?: number | null;
  ttft_ms?: number | null;
  input_tokens?: number;
  output_tokens?: number;
  estimated_cost_usd?: number;
}

export interface ConversationSummary {
  id: string;
  title: string;
  created_at: string;
  updated_at: string;
  messages: ChatMessageItem[];
}

export interface EvaluationRunItem {
  id: string;
  name: string;
  status: string;
  dataset_version: string;
  git_commit: string | null;
  config: Record<string, unknown>;
  metrics: {
    retrieval?: Record<string, number>;
    "recall@5_ci_95"?: [number, number, number];
    generation?: Record<string, number>;
    reliability?: Record<string, number>;
    category_hit_rate_at_5?: Record<string, number>;
  };
  latency_stats: Record<string, number>;
  cost_stats: Record<string, unknown>;
  failure_summary: {
    total_failures?: number;
    by_category?: Record<string, number>;
    examples?: Array<Record<string, unknown>>;
  };
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
}

export interface PublishedReportsResponse {
  available: boolean;
  generated_at?: string;
  split?: string;
  dataset_version?: string;
  experiments: Array<{
    experiment: string;
    group: string;
    config: Record<string, unknown>;
    retrieval: Record<string, number>;
    "recall@5_ci_95": [number, number, number];
    generation: Record<string, number>;
    reliability: Record<string, number>;
    category_hit_rate_at_5: Record<string, number>;
    latency: Record<string, number>;
    cost: Record<string, number>;
    failures: {
      total: number;
      by_category: Record<string, number>;
    };
  }>;
  failure_analysis: Array<{
    question_id: string;
    question: string;
    category: string;
    expected_answer: string;
    actual_answer: string;
    failure_category: string;
    root_cause: string;
    suggested_improvement: string;
  }>;
}

export interface SystemStats {
  documents_total: number;
  documents_ready: number;
  documents_failed: number;
  chunks_total: number;
  queries_total: number;
  abstention_rate: number;
  total_input_tokens: number;
  total_output_tokens: number;
  total_estimated_cost_usd: number;
  latency: {
    count: number;
    p50_ms: number;
    p95_ms: number;
    avg_embedding_ms: number;
    avg_retrieval_ms: number;
    avg_rerank_ms: number;
    avg_generation_ms: number;
    avg_ttft_ms: number | null;
  };
  recent_queries: Array<{
    request_id: string;
    endpoint: string;
    query_text: string;
    retrieval_method: string;
    total_ms: number;
    input_tokens: number;
    output_tokens: number;
    estimated_cost_usd: number;
    abstained: boolean;
    created_at: string;
  }>;
}

export interface ReadinessInfo {
  ready: boolean;
  database: string;
  embedding_model: string;
  embedding_loaded: boolean;
  reranker_model: string;
  reranker_loaded: boolean;
  llm_provider: string;
}
