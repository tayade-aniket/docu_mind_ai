# Experiment & Ablation Findings

All experiments ran on `golden_120_v1` (`120` questions: `100` answerable + `20` unanswerable) using the exact same corpus and relevance anchors (`evaluation/reports/benchmark_summary.json`).

## Strategy Comparison (Exp 1–4, `chunk_size=400`, `top_k=5`)

| Experiment | Strategy | Recall@5 (95% CI) | MRR@10 | nDCG@10 | Faithfulness | Refusal Acc | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Exp1_BM25_Baseline` | `bm25` | 0.9150 `[0.868, 0.957]` | 0.9226 | 0.9088 | 0.6632 | 0.3500 | 5.9 | 12.3 |
| `Exp2_Dense_BGE_Small` | `dense` | 0.9000 `[0.847, 0.947]` | 0.8521 | 0.8664 | 0.7722 | 0.5500 | 72.3 | 166.7 |
| `Exp3_Hybrid_RRF_k60` | `hybrid` | 0.9250 `[0.880, 0.962]` | 0.9082 | 0.9055 | 0.7417 | 0.3500 | 75.0 | 131.3 |
| `Exp4_Hybrid_RRF_CrossEncoder` | `hybrid_rerank` | **0.9383** `[0.898, 0.975]` | **0.9503** | **0.9359** | **0.9042** | **0.9500** | 3267.1 | 6166.9 |

## Key Engineering Takeaways
1. **Why Dense-Only Lost to BM25 (`0.9000` vs `0.9150`):** Technical queries containing exact symbols (`ef_construction`, `INC-2026-0914`, `OOMKilled`, `exports.dlq`) are retrieved immediately at rank 1 by BM25, whereas dense bi-encoders blur exact identifiers.
2. **RRF Recovers Recall (`0.9250`, Hit Rate@5 = `98%`):** Combining sparse and dense rankings catches both exact identifiers and conceptual paraphrases, though raw RRF scores cannot cleanly separate unanswerable queries (`Refusal Acc = 35%`).
3. **Cross-Encoder Reranking Unlocked Reliability (`Refusal Acc: 35% -> 95%`):** Sigmoid-calibrated `ms-marco-MiniLM-L-6-v2` logits improved MRR@10 (`+0.042` over RRF) and gave a calibrated confidence signal to reject 19/20 out-of-corpus queries, at the trade-off of ~3.3s median CPU inference latency on 2 threads.
4. **Chunk Size (`150` vs `400` vs `800`):** Smaller 150-token chunks (`Exp5_ChunkSize_150`, 29 chunks) raised Recall@5 to `0.9433`, improved Ambiguous Hit@5 (`0.9333` vs `0.8667`), and cut Cross-Encoder p95 latency from `6,167 ms` to `3,915 ms` because transformer self-attention scales quadratically with sequence length.
5. **Rerank Candidate Pool (`10` vs `20` vs `40`):** `Exp8_RerankPool_10` achieved `0.9483` Recall@5 while halving reranker compute compared to `pool=20`.
