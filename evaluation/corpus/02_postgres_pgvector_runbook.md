# PostgreSQL 16 and pgvector Tuning Runbook

## 1. Memory and Query Planner Settings
Production vector search nodes run PostgreSQL 16.4 with `pgvector` 0.7.4 on 32 GB RAM NVMe instances. Set `shared_buffers = 8GB` (25% of system RAM), `effective_cache_size = 24GB`, and `work_mem = 64MB` to keep hash joins and sort operations in memory without exhausting RAM under concurrent connections. Set `random_page_cost = 1.1` because NVMe SSD random reads nearly match sequential read speed.

## 2. HNSW Vector Index Parameters
For 384-dimensional normalized `BAAI/bge-small-en-v1.5` embeddings, build the HNSW index with `vector_cosine_ops`, `m = 16`, and `ef_construction = 64`. Higher `m` values (such as 32) improve recall on >1M vectors but roughly double index memory footprint. At query time, default `hnsw.ef_search = 40`; bump `SET LOCAL hnsw.ef_search = 100` for high-recall batch evaluation queries.

## 3. Full-Text Search (tsvector) and Hybrid Queries
Keyword search uses a GIN index over `to_tsvector('english', content)`. Note that English stemming folds words like `embeddings` and `embedded` to `embed`, which helps recall on prose but can miss exact identifier matches like `OOMKilled` or `ef_construction`. Always run `VACUUM ANALYZE document_chunks` after bulk ingesting more than 10,000 chunks so the planner updates row statistics and avoids sequential scans.

## 4. Connection Pooling
Use PgBouncer in transaction pooling mode in front of PostgreSQL with `default_pool_size = 40` and `max_client_conn = 400`. Never configure PostgreSQL `max_connections` above 150 directly because per-backend memory overhead degrades cache hit ratios during traffic spikes.
