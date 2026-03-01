from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
import numpy as np
from pymilvus import MilvusClient, DataType, CollectionSchema, FieldSchema

from .config import AppConfig

logger = logging.getLogger(__name__)


_RETRY_ATTEMPTS = 3
_RETRY_BACKOFFS = [1.0, 2.0, 4.0]


class EmbeddingClient:
    """Async Ollama embedding + description client with retry logic."""

    def __init__(self, cfg: AppConfig):
        self._base = cfg.embedding.ollama_url.rstrip("/")
        self._embed_model = cfg.embedding.embed_model
        self._gen_model = cfg.embedding.generate_model
        self._dim = cfg.embedding.embed_dim
        self._client = httpx.AsyncClient(timeout=60.0)

    async def _post_with_retry(self, url: str, json: dict) -> httpx.Response:
        """POST with exponential backoff retry on transient errors."""
        last_exc: Exception | None = None
        for attempt in range(_RETRY_ATTEMPTS):
            try:
                resp = await self._client.post(url, json=json)
                resp.raise_for_status()
                return resp
            except (httpx.ConnectError, httpx.TimeoutException, httpx.HTTPStatusError) as e:
                last_exc = e
                if isinstance(e, httpx.HTTPStatusError) and e.response.status_code < 500:
                    raise  # Don't retry client errors (4xx)
                if attempt < _RETRY_ATTEMPTS - 1:
                    delay = _RETRY_BACKOFFS[attempt]
                    logger.warning("Ollama request failed (attempt %d/%d): %s — retrying in %.0fs", attempt + 1, _RETRY_ATTEMPTS, e, delay)
                    await asyncio.sleep(delay)
        raise last_exc  # type: ignore[misc]

    async def embed(self, text: str) -> np.ndarray:
        if not text or not text.strip():
            return np.zeros(self._dim, dtype=np.float32)
        resp = await self._post_with_retry(
            f"{self._base}/api/embed",
            json={"model": self._embed_model, "input": text, "dimensions": self._dim},
        )
        data = resp.json()
        embeddings = data.get("embeddings") or []
        if not embeddings:
            raise ValueError(f"Ollama returned empty embeddings list (text length={len(text)})")
        vec = np.array(embeddings[0], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        """Embed multiple texts in a single Ollama /api/embed request."""
        if not texts:
            return []
        if len(texts) == 1:
            return [await self.embed(texts[0])]
        resp = await self._post_with_retry(
            f"{self._base}/api/embed",
            json={"model": self._embed_model, "input": texts, "dimensions": self._dim},
        )
        data = resp.json()
        results: list[np.ndarray] = []
        for emb in data["embeddings"]:
            vec = np.array(emb, dtype=np.float32)
            norm = np.linalg.norm(vec)
            if norm > 0:
                vec = vec / norm
            results.append(vec)
        return results

    async def describe(self, text: str) -> str:
        prompt = (
            "Generate a concise, descriptive title for the following text, writing or conversation:\n ---TEXT START---\n"
            + text[:4000] + 
            "\n ---TEXT END---\n\nGenerate a concise, descriptive title for above text, writing or conversation.\nRequirements:\n - Focus on the main topic or task\n - Use active, clear language\n - No quotes or special formatting\n - Keep the title in the text's original language, especially for names.\n - If the TEXT is empty, output \"Empty\".\n - If the TEXT contain very few characters, repeat the TEXT without special characters.\n\nDO NOT output anything else, write your top recommended title only."
        )
        resp = await self._post_with_retry(
            f"{self._base}/api/generate",
            json={"model": self._gen_model, "prompt": prompt, "stream": False, "think": False},
        )
        return resp.json().get("response", "").strip()

    async def close(self) -> None:
        await self._client.aclose()


def _blob_to_ndarray(blob: bytes) -> np.ndarray:
    """Legacy helper for one-time migration from SQLite BLOB embeddings."""
    return np.frombuffer(blob, dtype=np.float32).copy()


_COLLECTION = "node_embeddings"


class VectorIndex:
    """Milvus Lite vector index (cosine similarity, auto-persisted)."""

    def __init__(self, dim: int, path: str | None = None):
        self._dim = dim
        self._path = path
        self._client: MilvusClient | None = None

    def load_or_create(self) -> None:
        uri = self._path or "milvus_vectors.db"
        self._client = MilvusClient(uri=uri)
        if not self._client.has_collection(_COLLECTION):
            schema = self._client.create_schema()
            schema.add_field("id", DataType.VARCHAR, is_primary=True, max_length=128)
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self._dim)
            index_params = self._client.prepare_index_params()
            index_params.add_index(field_name="embedding", metric_type="COSINE", index_type="FLAT")
            self._client.create_collection(
                collection_name=_COLLECTION,
                schema=schema,
                index_params=index_params,
            )
            logger.info("Created Milvus collection %s (dim=%d)", _COLLECTION, self._dim)
        else:
            logger.info("Opened Milvus collection %s (%d vectors)", _COLLECTION, self.size)

    def add(self, node_id: str, vec: np.ndarray) -> None:
        self._client.upsert(
            collection_name=_COLLECTION,
            data=[{"id": node_id, "embedding": vec.astype(np.float32).tolist()}],
        )

    def add_batch(self, items: list[tuple[str, np.ndarray]]) -> None:
        if not items:
            return
        data = [
            {"id": nid, "embedding": vec.astype(np.float32).tolist()}
            for nid, vec in items
        ]
        self._client.upsert(collection_name=_COLLECTION, data=data)

    def remove(self, node_ids: list[str]) -> None:
        if not node_ids:
            return
        self._client.delete(
            collection_name=_COLLECTION,
            filter=f"id in {node_ids}",
        )

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self.size == 0:
            return []
        k = min(k, self.size)
        results = self._client.search(
            collection_name=_COLLECTION,
            data=[query.astype(np.float32).tolist()],
            limit=k,
            output_fields=["id"],
        )
        out: list[tuple[str, float]] = []
        for hit in results[0]:
            out.append((hit["id"], float(hit["distance"])))
        return out

    def get_vector(self, node_id: str) -> np.ndarray | None:
        rows = self._client.get(
            collection_name=_COLLECTION,
            ids=[node_id],
            output_fields=["embedding"],
        )
        if not rows:
            return None
        return np.array(rows[0]["embedding"], dtype=np.float32)

    def save(self) -> None:
        """No-op: Milvus Lite auto-persists."""

    def save_if_dirty(self) -> None:
        """No-op: Milvus Lite auto-persists."""

    def close(self) -> None:
        if self._client:
            self._client.close()
            self._client = None

    @property
    def size(self) -> int:
        if not self._client:
            return 0
        stats = self._client.get_collection_stats(_COLLECTION)
        return int(stats["row_count"])
