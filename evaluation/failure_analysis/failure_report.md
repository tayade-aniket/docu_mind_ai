# Failure Analysis Report (Exp4: Hybrid RRF + Cross-Encoder)

Total flagged cases: **49**

## Breakdown by Category

- `abstention_failure`: 11
- `context_construction_failure`: 3
- `generation_failure`: 33
- `ranking_failure`: 2

## Representative Failure Cases

### F02 (factual_lookup) — `generation_failure`
- **Question:** What is the gRPC client deadline between internal CloudScale services?
- **Root cause:** Relevant chunks retrieved, but generated answer missed key expected facts.
- **Suggested improvement:** Refine synthesis ranking or prompt instructions for direct fact extraction.

### F03 (factual_lookup) — `generation_failure`
- **Question:** How long does the CloudScale circuit breaker stay open after tripping?
- **Root cause:** Low faithfulness (0.67); claims exceeded retrieved context.
- **Suggested improvement:** Lower LLM temperature and constrain synthesis to extracted evidence sentences.

### F05 (factual_lookup) — `generation_failure`
- **Question:** How often are JWKS public keys refreshed at the edge gateway?
- **Root cause:** Relevant chunks retrieved, but generated answer missed key expected facts.
- **Suggested improvement:** Refine synthesis ranking or prompt instructions for direct fact extraction.

### F06 (factual_lookup) — `generation_failure`
- **Question:** What is shared_buffers set to on the 32 GB RAM PostgreSQL nodes?
- **Root cause:** Relevant chunks retrieved, but generated answer missed key expected facts.
- **Suggested improvement:** Refine synthesis ranking or prompt instructions for direct fact extraction.

### F08 (factual_lookup) — `abstention_failure`
- **Question:** What is the maximum allowed file upload size in the API security policy?
- **Root cause:** Relevant chunk was retrieved in top_k, but evidence threshold caused a false refusal.
- **Suggested improvement:** Calibrate min_evidence_score using dev split precision-recall curve.

### F11 (factual_lookup) — `generation_failure`
- **Question:** How many attempts before a failed export job moves to exports.dlq?
- **Root cause:** Relevant chunks retrieved, but generated answer missed key expected facts.
- **Suggested improvement:** Refine synthesis ranking or prompt instructions for direct fact extraction.

### F12 (factual_lookup) — `generation_failure`
- **Question:** After how many days are telemetry.events.v2 Kafka events archived to Parquet?
- **Root cause:** Relevant chunks retrieved, but generated answer missed key expected facts.
- **Suggested improvement:** Refine synthesis ranking or prompt instructions for direct fact extraction.

### F13 (factual_lookup) — `generation_failure`
- **Question:** What is random_page_cost set to on NVMe PostgreSQL instances?
- **Root cause:** Relevant chunks retrieved, but generated answer missed key expected facts.
- **Suggested improvement:** Refine synthesis ranking or prompt instructions for direct fact extraction.

### F19 (factual_lookup) — `generation_failure`
- **Question:** What embedding dimension and token window does BAAI/bge-small-en-v1.5 have?
- **Root cause:** Low faithfulness (0.33); claims exceeded retrieved context.
- **Suggested improvement:** Lower LLM temperature and constrain synthesis to extracted evidence sentences.

### F21 (factual_lookup) — `generation_failure`
- **Question:** What is the Monthly Uptime Percentage SLA for Enterprise tier customers?
- **Root cause:** Low faithfulness (0.50); claims exceeded retrieved context.
- **Suggested improvement:** Lower LLM temperature and constrain synthesis to extracted evidence sentences.
