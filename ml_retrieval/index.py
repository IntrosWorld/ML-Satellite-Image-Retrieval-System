from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class SearchResult:
    index: int
    score: float


class VectorIndex:
    def __init__(self, dim: int):
        self.dim = dim
        self._embeddings: np.ndarray | None = None
        self._faiss_index = None

    def add(self, embeddings: np.ndarray) -> None:
        vectors = _normalize(np.asarray(embeddings, dtype=np.float32))
        if vectors.ndim != 2 or vectors.shape[1] != self.dim:
            raise ValueError(f"Expected embeddings with shape Nx{self.dim}")
        self._embeddings = vectors
        try:
            import faiss

            index = faiss.IndexFlatIP(self.dim)
            index.add(vectors)
            self._faiss_index = index
        except Exception:
            self._faiss_index = None

    def search(self, query: np.ndarray, top_k: int = 10) -> list[SearchResult]:
        if self._embeddings is None:
            raise RuntimeError("Index is empty")
        q = _normalize(np.asarray(query, dtype=np.float32).reshape(1, -1))
        if self._faiss_index is not None:
            scores, indices = self._faiss_index.search(q, top_k)
            return [SearchResult(int(i), float(s)) for i, s in zip(indices[0], scores[0]) if i >= 0]
        scores = self._embeddings @ q[0]
        order = np.argsort(-scores)[:top_k]
        return [SearchResult(int(i), float(scores[i])) for i in order]

    def save(self, output_dir: str | Path) -> None:
        path = Path(output_dir)
        path.mkdir(parents=True, exist_ok=True)
        if self._embeddings is None:
            raise RuntimeError("Index is empty")
        np.save(path / "embeddings.npy", self._embeddings)

    @classmethod
    def load(cls, output_dir: str | Path) -> "VectorIndex":
        embeddings = np.load(Path(output_dir) / "embeddings.npy")
        index = cls(dim=embeddings.shape[1])
        index.add(embeddings)
        return index


def _normalize(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=1, keepdims=True).clip(min=1e-8)
    return vectors / norms

