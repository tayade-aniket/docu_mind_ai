# CloudScale Microservices Architecture Specification

## 1. Ingestion and Event Streaming
CloudScale processes incoming telemetry events through Apache Kafka topic `telemetry.events.v2` configured with 24 partitions and a replication factor of 3. Producers must set `acks=all` and attach an idempotency UUIDv4 header (`X-Idempotency-Key`) to prevent duplicate billing entries during network retries. Events older than 7 days are compacted and archived to cold object storage in Parquet format.

## 2. Service-to-Service Communication and Deadlines
Internal synchronous calls between the API Gateway and downstream Order, Inventory, and Billing services use gRPC over mutual TLS (mTLS). Every gRPC client enforces a strict 1200 millisecond deadline (`grpc_deadline_ms=1200`) and wraps downstream calls in a circuit breaker that opens after 5 consecutive 5xx failures within a 10-second sliding window. Once open, the circuit breaker remains tripped for 30 seconds before allowing 3 half-open probe requests.

## 3. Caching and Session State
Hot product catalog lookups are cached in Redis Cluster with a Time-To-Live (TTL) of 300 seconds and a jitter of plus or minus 30 seconds to avoid thundering-herd cache stampedes. User session tokens are never stored in Redis; instead, stateless short-lived JWTs with a 15-minute expiry are validated locally at the edge gateway using cached JWKS public keys refreshed every 6 hours.

## 4. Asynchronous Worker Queues
Background export jobs (CSV and PDF invoices) run on dedicated worker pods reading from the `exports.jobs` queue. Each worker has a visibility timeout of 180 seconds and moves messages that fail 4 consecutive attempts into `exports.dlq` (Dead Letter Queue) for manual inspection by the on-call engineer.
