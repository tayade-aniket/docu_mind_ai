# Evaluation Methodology — DocuMind AI

## 1. Corpus & Golden Dataset (`golden_120_v1`)
- **Provenance:** `curated_synthetic_corpus_v1` (transparently labeled synthetic multi-format enterprise corpus + manually authored, anchor-verified Q&A pairs).
- **Corpus Documents (8 files across 4 formats):**
  - Markdown: `01_cloudscale_architecture.md`, `02_postgres_pgvector_runbook.md`
  - PDF (PyMuPDF): `03_api_security_policy.pdf` (3 pages), `04_incident_postmortem_2026_09.pdf` (2 pages)
  - DOCX (`python-docx` with tables): `05_ml_serving_guidelines.docx`, `06_customer_sla_enterprise.docx`
  - Plain Text: `07_kubernetes_deployment_notes.txt`, `08_remote_engineering_handbook.txt`
- **Question Distribution (120 Total: 40 `dev` / 80 `test`):**
  - `factual_lookup`: 30
  - `conceptual`: 20
  - `multi_hop`: 20
  - `technical_terminology`: 15
  - `ambiguous`: 15
  - `unanswerable`: 20 (`answerable: false`, `expected_abstention: true`)

## 2. Dynamic Relevance Resolution
Instead of hardcoding database UUIDs (which break across database resets and chunk-size ablations), every answerable question carries `relevant_doc_filenames` and verified `evidence_anchors`. During evaluation, `resolve_relevant_chunks()` resolves ground-truth chunk IDs dynamically for whatever chunking configuration is under test.

## 3. Metric Definitions
- **Retrieval (`K` = 1, 3, 5, 10):** Computed strictly over the 100 answerable queries (since 0-relevant-doc queries have undefined `0/0` Recall/MRR):
  - `Precision@K`, `Recall@K`, `Hit Rate@K`, `MRR@K`, `nDCG@K` (binary relevance), plus 1,000-resample 95% bootstrap confidence intervals on `Recall@5`.
- **Generation (`LocalGroundedSynthesizer` deterministic baseline):**
  - `Faithfulness`: fraction of answer sentences (`>12` chars) with `>= 45%` non-stopword token recall against cited/retrieved chunks.
  - `Context Precision` & `Context Recall`: rank-weighted precision and chunk recall over retrieved context.
  - `Answer Relevancy` & `Answer Correctness`: query-answer term coverage and token-F1 against `expected_answer`.
  - `Citation Accuracy`: fraction of `[Ck]` tags pointing to valid, relevant retrieved chunks.
- **Reliability:**
  - `Correct Refusal Rate` (unanswerable queries refused), `False Refusal Rate` (answerable queries mistakenly refused), `Unsupported Claim Rate` (answered queries with faithfulness `< 0.70`), `Citation Validity Rate`, and `Evaluation Failure Rate` (never silently dropping errored examples).

## 4. Reproducing the Evaluation
```bash
# Re-generate corpus & verify all evidence anchors
python evaluation/scripts/build_corpus_and_dataset.py

# Run all 8 experiments (creates JSON, CSV, Markdown, and failure reports)
python evaluation/benchmarks/run_benchmarks.py --split all --no-resume
```
