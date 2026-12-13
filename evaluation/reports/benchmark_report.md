# DocuMind AI Benchmark Report (all split)

Generated: `2026-12-13T16:01:22.823243+00:00` | Dataset: `golden_120_v1`

| Experiment | Strategy | Recall@5 | Delta vs BM25 | MRR@10 | nDCG@10 | Faithfulness | Refusal Acc | p50 (ms) | p95 (ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Exp1_BM25_Baseline | bm25 | 0.9150 | +0.0000 | 0.9226 | 0.9088 | 0.6632 | 0.3500 | 5.9 | 12.3 |
| Exp2_Dense_BGE_Small | dense | 0.9000 | -0.0150 | 0.8521 | 0.8664 | 0.7722 | 0.5500 | 72.3 | 166.7 |
| Exp3_Hybrid_RRF_k60 | hybrid | 0.9250 | +0.0100 | 0.9082 | 0.9055 | 0.7417 | 0.3500 | 75.0 | 131.3 |
| Exp4_Hybrid_RRF_CrossEncoder | hybrid_rerank | 0.9383 | +0.0233 | 0.9503 | 0.9359 | 0.9042 | 0.9500 | 3267.1 | 6166.9 |
| Exp5_ChunkSize_150 | hybrid_rerank | 0.9433 | +0.0283 | 0.9513 | 0.9292 | 0.9069 | 0.9500 | 1930.0 | 3914.9 |
| Exp5_ChunkSize_800 | hybrid_rerank | 0.9383 | +0.0233 | 0.9503 | 0.9359 | 0.9042 | 0.9500 | 3052.1 | 4568.9 |
| Exp6_TopK_3 | hybrid_rerank | 0.9383 | +0.0233 | 0.9503 | 0.9359 | 0.9104 | 0.9500 | 68.7 | 132.7 |
| Exp6_TopK_10 | hybrid_rerank | 0.9383 | +0.0233 | 0.9503 | 0.9359 | 0.9042 | 0.9500 | 74.6 | 111.7 |
| Exp7_EmbedModel_MiniLM_L6_v2 | dense | 0.9083 | -0.0067 | 0.8666 | 0.8726 | 0.7764 | 0.4000 | 38.0 | 56.5 |
| Exp8_RerankPool_10 | hybrid_rerank | 0.9483 | +0.0333 | 0.9497 | 0.9310 | 0.9083 | 0.9500 | 75.0 | 131.8 |
| Exp8_RerankPool_40 | hybrid_rerank | 0.9383 | +0.0233 | 0.9501 | 0.9339 | 0.9042 | 0.9500 | 308.5 | 1059.4 |