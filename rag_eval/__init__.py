"""Retrieval quality metrics for RAG-style systems. No dependencies."""

from __future__ import annotations

from typing import Iterable

__version__ = "0.1.0"


def precision_at_k(retrieved: Iterable[str], relevant: set[str], k: int) -> float:
    top = list(retrieved)[:k]
    if not top:
        return 0.0
    return sum(1 for item in top if item in relevant) / len(top)


def recall_at_k(retrieved: Iterable[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    top = list(retrieved)[:k]
    return sum(1 for item in top if item in relevant) / len(relevant)


def reciprocal_rank(retrieved: Iterable[str], relevant: set[str]) -> float:
    for rank, item in enumerate(retrieved, start=1):
        if item in relevant:
            return 1.0 / rank
    return 0.0


def evaluate(queries: list[dict], k: int = 5) -> dict:
    """Each query: {'retrieved': [...], 'relevant': [...]}."""
    if not queries:
        return {}
    p = sum(precision_at_k(q["retrieved"], set(q["relevant"]), k) for q in queries) / len(queries)
    r = sum(recall_at_k(q["retrieved"], set(q["relevant"]), k) for q in queries) / len(queries)
    mrr = sum(reciprocal_rank(q["retrieved"], set(q["relevant"])) for q in queries) / len(queries)
    return {"queries": len(queries), "k": k, "precision@k": round(p, 4), "recall@k": round(r, 4), "mrr": round(mrr, 4)}
