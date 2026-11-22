"""Meaning-based search: passages and questions are turned into vectors by an embedding
model, and the closest passages (by cosine similarity) are returned.

The model is loaded from a local folder only (``models/``); nothing is fetched at search
time. Any object with ``encode(list[str]) -> np.ndarray`` can be used, which is how the
tests run without a model.
"""
from __future__ import annotations

from pathlib import Path
from typing import Protocol

import numpy as np

from .keyword import top_k


class Embedder(Protocol):
    name: str

    def encode(self, texts: list[str]) -> np.ndarray: ...


class LocalSentenceModel:
    """A sentence-transformers model stored on disk."""

    def __init__(self, path: Path, query_prefix: str = "", batch_size: int = 32):
        from sentence_transformers import SentenceTransformer  # optional dependency
        self.model = SentenceTransformer(str(path), device="cpu")
        self.name = Path(path).name
        self.query_prefix = query_prefix
        self.batch_size = batch_size

    def encode(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        if is_query and self.query_prefix:
            texts = [self.query_prefix + t for t in texts]
        v = self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                              show_progress_bar=False, convert_to_numpy=True)
        return v.astype(np.float32)


class FastEmbedModel:
    """An ONNX embedding model run by fastembed (no PyTorch), downloaded once into
    ``cache_dir``. For BAAI/bge-small-en-v1.5, fastembed 0.9.1 loads Qdrant's quantised ONNX
    export, and ``query_embed`` adds NO query instruction: questions and passages are embedded
    the same way. (Checked after the outside review: adding BGE's instruction did not help on
    the frozen questions, so the evaluated behaviour was kept and is described as it is.)"""

    def __init__(self, name: str, cache_dir: Path, threads: int | None = None):
        from fastembed import TextEmbedding  # optional dependency
        cache_dir.mkdir(parents=True, exist_ok=True)
        self.model = TextEmbedding(model_name=name, cache_dir=str(cache_dir), threads=threads)
        self.name = name

    def encode(self, texts: list[str], is_query: bool = False, batch_size: int = 16) -> np.ndarray:
        # small batches: long passages in the default batch of 256 used over 2 GB of memory
        if is_query:
            it = self.model.query_embed(texts)
        else:
            it = self.model.passage_embed(texts, batch_size=batch_size)
        return np.asarray(list(it), dtype=np.float32)


class DenseIndex:
    def __init__(self, vectors: np.ndarray):
        v = np.asarray(vectors, np.float32)
        norms = np.linalg.norm(v, axis=1, keepdims=True)
        self.vectors = v / np.maximum(norms, 1e-12)

    def search(self, query_vector: np.ndarray, k: int = 10) -> list[tuple[int, float]]:
        q = np.asarray(query_vector, np.float32).ravel()
        q = q / max(float(np.linalg.norm(q)), 1e-12)
        s = self.vectors @ q
        return top_k(s - s.min() + 1e-6, k) if len(s) else []  # shift so every passage can rank

    def save(self, path: Path) -> None:
        np.save(path, self.vectors)

    @classmethod
    def load(cls, path: Path) -> "DenseIndex":
        return cls(np.load(path))


def rrf(rankings: list[list[int]], k: int = 60) -> list[tuple[int, float]]:
    """Reciprocal rank fusion: each list gives a passage 1 / (k + its rank). Robust to the
    two searchers scoring on completely different scales."""
    score: dict[int, float] = {}
    for ranking in rankings:
        for rank, idx in enumerate(ranking, start=1):
            score[idx] = score.get(idx, 0.0) + 1.0 / (k + rank)
    return sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
