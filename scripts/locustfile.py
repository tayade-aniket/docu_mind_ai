"""Locust load test simulating concurrent search, chat, and health checks.

Usage:
  locust -f scripts/locustfile.py --host http://localhost:8000 --users 20 --spawn-rate 4 --run-time 1m --headless
"""

import random

from locust import HttpUser, between, task

SAMPLE_QUERIES = [
    "How many partitions does telemetry.events.v2 have?",
    "Why did INC-2026-0914 exhaust the PgBouncer connection pool?",
    "What HNSW m and ef_construction parameters are configured for pgvector?",
    "What is the Enterprise RTO and RPO?",
    "What happens when an export worker exceeds 2Gi memory?",
    "What is the company dental insurance provider?",
]


class DocuMindUser(HttpUser):
    wait_time = between(0.5, 2.0)

    @task(2)
    def health_check(self) -> None:
        self.client.get("/health")

    @task(5)
    def hybrid_search(self) -> None:
        self.client.post(
            "/api/v1/search",
            json={
                "query": random.choice(SAMPLE_QUERIES),
                "strategy": "hybrid_rerank",
                "top_k": 5,
            },
        )

    @task(3)
    def rag_chat(self) -> None:
        self.client.post(
            "/api/v1/chat",
            json={
                "question": random.choice(SAMPLE_QUERIES),
                "strategy": "hybrid_rerank",
                "top_k": 5,
            },
        )
