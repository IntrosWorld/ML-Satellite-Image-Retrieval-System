from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class RetrievalWeights:
    embedding: float = 0.50
    labels: float = 0.25
    topology: float = 0.20
    confidence: float = 0.05


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return 0.0 if denom == 0 else float(np.dot(a, b) / denom)


def label_similarity(query_labels: set[str], candidate_labels: set[str]) -> float:
    if not query_labels and not candidate_labels:
        return 0.0
    union = query_labels | candidate_labels
    return len(query_labels & candidate_labels) / len(union) if union else 0.0


def rerank_candidates(
    query_embedding: np.ndarray,
    candidate_embeddings: np.ndarray,
    query_labels: set[str],
    candidate_labels: list[set[str]],
    query_topology: np.ndarray | None,
    candidate_topologies: list[np.ndarray | None],
    base_confidences: np.ndarray | None = None,
    weights: RetrievalWeights = RetrievalWeights(),
) -> list[tuple[int, float]]:
    scores: list[tuple[int, float]] = []
    if base_confidences is None:
        base_confidences = np.ones(len(candidate_embeddings), dtype=np.float32)

    for idx, embedding in enumerate(candidate_embeddings):
        emb_score = (cosine(query_embedding, embedding) + 1.0) / 2.0
        lab_score = label_similarity(query_labels, candidate_labels[idx])
        topo_score = 0.0
        if query_topology is not None and candidate_topologies[idx] is not None:
            topo_score = (cosine(query_topology, candidate_topologies[idx]) + 1.0) / 2.0
        final = (
            weights.embedding * emb_score
            + weights.labels * lab_score
            + weights.topology * topo_score
            + weights.confidence * float(base_confidences[idx])
        )
        scores.append((idx, float(final)))
    return sorted(scores, key=lambda item: item[1], reverse=True)

