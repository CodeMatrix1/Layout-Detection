"""FAISS-based semantic retrieval."""

from __future__ import annotations

from dataclasses import dataclass

import faiss
import numpy as np

from .embedding import Embedder
from .models import Chunk


@dataclass
class RetrievalResult:
    chunk: Chunk
    score: float
    rank: int


class ChunkIndex:
    """In-memory FAISS index over chunk embeddings."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or Embedder()
        self.chunks: list[Chunk] = []
        self._index: faiss.IndexFlatIP | None = None
        self._dim: int = 0

    def build(self, chunks: list[Chunk]) -> None:
        self.chunks = list(chunks)
        if not self.chunks:
            self._index = None
            return
        vectors = self.embedder.encode_chunks(self.chunks)
        self._dim = vectors.shape[1]
        self._index = faiss.IndexFlatIP(self._dim)
        self._index.add(vectors)

    def search(self, query: str, top_k: int = 5) -> list[RetrievalResult]:
        if self._index is None or not self.chunks:
            return []
        qvec = self.embedder.encode([query])
        k = min(top_k, len(self.chunks))
        scores, indices = self._index.search(qvec, k)
        results: list[RetrievalResult] = []
        for rank, (idx, score) in enumerate(zip(indices[0], scores[0]), start=1):
            if idx < 0:
                continue
            results.append(
                RetrievalResult(
                    chunk=self.chunks[int(idx)],
                    score=float(score),
                    rank=rank,
                )
            )
        return results
