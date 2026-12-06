"""Vector storage: ChromaDB for real use, an in-memory store for tests and quick demos."""

from __future__ import annotations

import hashlib
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

Metadata = dict[str, str | int | float | bool]
Where = dict[str, Any]  # {"field": value} or {"field": {"$in": [...]}}; all conditions are ANDed


@dataclass(frozen=True)
class Record:
    id: str
    text: str
    metadata: Metadata = field(default_factory=dict)


@dataclass(frozen=True)
class Hit:
    id: str
    text: str
    metadata: Metadata
    score: float  # cosine similarity, higher is better


class VectorStore(Protocol):
    def upsert(self, records: Sequence[Record]) -> None: ...
    def has_document(self, doc_id: str) -> bool: ...
    def query(self, text: str, k: int = 4, where: Where | None = None) -> list[Hit]: ...
    def count(self) -> int: ...


def clean_metadata(metadata: dict[str, Any]) -> Metadata:
    """Chroma accepts only str/int/float/bool values and rejects None."""
    out: Metadata = {}
    for key, value in metadata.items():
        if value is None:
            continue
        out[key] = value if isinstance(value, (str, int, float, bool)) else str(value)
    return out


def _matches(metadata: Metadata, where: Where | None) -> bool:
    if not where:
        return True
    for key, cond in where.items():
        value = metadata.get(key)
        if isinstance(cond, dict):
            if "$in" in cond and value not in cond["$in"]:
                return False
            if "$eq" in cond and value != cond["$eq"]:
                return False
        elif value != cond:
            return False
    return True


def to_chroma_where(where: Where | None) -> dict | None:
    """Convert a flat AND filter to Chroma's syntax (multiple keys need an explicit $and)."""
    if not where:
        return None
    clauses = [{key: cond} for key, cond in where.items()]
    return clauses[0] if len(clauses) == 1 else {"$and": clauses}


# --------------------------------------------------------------------------- embedders
class HashingEmbedder:
    """Deterministic bag-of-words embedder with no model download.

    Good enough for unit tests and offline demos; use a sentence-transformers model
    (the default) for real retrieval quality.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim

    def __call__(self, texts: Sequence[str]) -> np.ndarray:
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for token in re.findall(r"[a-z0-9]+", text.lower()):
                if len(token) < 3:
                    continue
                digest = int(hashlib.md5(token.encode()).hexdigest()[:8], 16)  # noqa: S324 - not security
                vectors[row, digest % self.dim] += 1.0
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        return vectors / norms


class InMemoryVectorStore:
    def __init__(self, embedder: Callable[[Sequence[str]], np.ndarray] | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self._records: dict[str, Record] = {}
        self._vectors: dict[str, np.ndarray] = {}

    def upsert(self, records: Sequence[Record]) -> None:
        if not records:
            return
        vectors = self.embedder([r.text for r in records])
        for record, vector in zip(records, vectors, strict=True):
            self._records[record.id] = Record(record.id, record.text, clean_metadata(record.metadata))
            self._vectors[record.id] = np.asarray(vector, dtype=np.float32)

    def has_document(self, doc_id: str) -> bool:
        return any(r.metadata.get("doc_id") == doc_id for r in self._records.values())

    def query(self, text: str, k: int = 4, where: Where | None = None) -> list[Hit]:
        candidates = [r for r in self._records.values() if _matches(r.metadata, where)]
        if not candidates:
            return []
        q = np.asarray(self.embedder([text])[0], dtype=np.float32)
        q_norm = float(np.linalg.norm(q)) or 1.0
        scored = []
        for record in candidates:
            v = self._vectors[record.id]
            denom = q_norm * (float(np.linalg.norm(v)) or 1.0)
            scored.append(Hit(record.id, record.text, record.metadata, float(np.dot(q, v) / denom)))
        scored.sort(key=lambda h: h.score, reverse=True)
        return scored[:k]

    def count(self) -> int:
        return len(self._records)


class ChromaVectorStore:
    """Persistent ChromaDB collection using cosine distance and a sentence-transformers model."""

    def __init__(self, path: str, collection: str, embedding_model: str) -> None:
        import chromadb
        from chromadb.utils import embedding_functions

        self._client = chromadb.PersistentClient(path=path)
        embed = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=embedding_model)
        self._collection = self._client.get_or_create_collection(
            name=collection,
            embedding_function=embed,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert(self, records: Sequence[Record]) -> None:
        for start in range(0, len(records), 256):
            batch = records[start : start + 256]
            self._collection.upsert(
                ids=[r.id for r in batch],
                documents=[r.text for r in batch],
                metadatas=[clean_metadata(r.metadata) for r in batch],
            )

    def has_document(self, doc_id: str) -> bool:
        found = self._collection.get(where={"doc_id": doc_id}, limit=1)
        return bool(found.get("ids"))

    def query(self, text: str, k: int = 4, where: Where | None = None) -> list[Hit]:
        result = self._collection.query(
            query_texts=[text],
            n_results=k,
            where=to_chroma_where(where),
            include=["documents", "metadatas", "distances"],
        )
        ids = (result.get("ids") or [[]])[0]
        docs = (result.get("documents") or [[]])[0]
        metas = (result.get("metadatas") or [[]])[0]
        dists = (result.get("distances") or [[]])[0]
        hits = []
        for id_, doc, meta, dist in zip(ids, docs, metas, dists, strict=False):
            score = 1.0 - float(dist) if dist is not None and not math.isnan(dist) else 0.0
            hits.append(Hit(id_, doc or "", dict(meta or {}), score))
        return hits

    def count(self) -> int:
        return self._collection.count()


def build_vector_store(settings) -> VectorStore:
    if settings.vector_backend == "memory":
        return InMemoryVectorStore()
    settings.chroma_dir.mkdir(parents=True, exist_ok=True)
    return ChromaVectorStore(str(settings.chroma_dir), settings.chroma_collection, settings.embedding_model)
