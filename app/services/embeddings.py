"""Local embedding provider using Sentence Transformers or ChromaDB local ONNX all-MiniLM-L6-v2."""

from __future__ import annotations

import hashlib
import logging
import math
from typing import Protocol

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    """Protocol for local text embedding providers."""

    model_name: str

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed a batch of document texts."""
        ...

    def embed_query(self, query: str) -> list[float]:
        """Embed a single query string."""
        ...


class LocalEmbeddingService:
    """Offline-capable local embedding service.

    Priority order:
    1. `sentence_transformers.SentenceTransformer` if installed and loadable.
    2. ChromaDB's local ONNX `all-MiniLM-L6-v2` (`DefaultEmbeddingFunction`).
    """

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> None:
        self.model_name = model_name
        self._backend_name = "uninitialized"
        self._st_model = None
        self._onnx_ef = None

    def _initialize(self) -> None:
        if self._st_model is not None or self._onnx_ef is not None:
            return

        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            self._st_model = SentenceTransformer(self.model_name)
            self._backend_name = f"sentence-transformers:{self.model_name}"
            logger.info("Initialized SentenceTransformer backend: %s", self.model_name)
            return
        except Exception as exc:
            logger.info("SentenceTransformer unavailable (%s); using Chroma ONNX MiniLM-L6-v2", exc)

        try:
            from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

            self._onnx_ef = DefaultEmbeddingFunction()
            self._backend_name = "chromadb-onnx:all-MiniLM-L6-v2"
            logger.info("Initialized local ONNX embedding backend: all-MiniLM-L6-v2")
        except Exception as exc:
            logger.warning("ONNX embedding initialization failed (%s); falling back to deterministic hash embeddings", exc)
            self._backend_name = "deterministic-hash-fallback"

    @property
    def backend_name(self) -> str:
        self._initialize()
        return self._backend_name

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Compute local dense vector embeddings for document chunks."""
        if not texts:
            return []
        self._initialize()
        if self._st_model is not None:
            vectors = self._st_model.encode(texts, normalize_embeddings=True)
            return [vec.tolist() for vec in vectors]
        if self._onnx_ef is not None:
            raw = self._onnx_ef(texts)
            return [[float(x) for x in vec] for vec in raw]
        return [self._hash_embed(text) for text in texts]

    def embed_query(self, query: str) -> list[float]:
        """Compute local dense vector embedding for a search query."""
        return self.embed_documents([query])[0]

    @staticmethod
    def _hash_embed(text: str, dim: int = 384) -> list[float]:
        """Deterministic offline fallback embedding (only used if ONNX/ST are both unavailable)."""
        vec = [0.0] * dim
        for token in text.lower().split():
            digest = hashlib.sha256(token.encode("utf-8")).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if digest[4] % 2 == 0 else -1.0
            vec[idx] += sign
        norm = math.sqrt(sum(v * v for v in vec)) or 1.0
        return [v / norm for v in vec]
