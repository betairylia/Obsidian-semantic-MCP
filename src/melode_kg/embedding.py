from __future__ import annotations

import asyncio
import logging
import struct
from typing import Any

import faiss
import httpx
import numpy as np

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
            json={"model": self._embed_model, "input": text},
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
            json={"model": self._embed_model, "input": texts},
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
            "Generate a concise, descriptive title for the following text, writing or conversation:"
            + text[:4000] + 
            "\n\nGenerate a concise, descriptive title for above text, writing or conversation.\nRequirements:\n - Focus on the main topic or task\n - Use active, clear language\n - No quotes or special formatting\n - Keep the title in the text's original language, especially for names e.g., \"爱丽丝\", \"東雲絵名\", \"LLMs\"\n\nDO NOT output anything else, write your top recommended title only."
        )
        resp = await self._post_with_retry(
            f"{self._base}/api/generate",
            json={"model": self._gen_model, "prompt": prompt, "stream": False, "think": False},
        )
        return resp.json().get("response", "").strip()

    async def close(self) -> None:
        await self._client.aclose()


def ndarray_to_blob(arr: np.ndarray) -> bytes:
    return arr.astype(np.float32).tobytes()


def blob_to_ndarray(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32).copy()


class VectorIndex:
    """FAISS IndexIDMap wrapping IndexFlatIP (cosine via L2-normalized vecs)."""

    def __init__(self, dim: int, path: str | None = None):
        self._dim = dim
        self._path = path
        self._index = faiss.IndexIDMap(faiss.IndexFlatIP(dim))
        # node_id <-> int64 ID mapping
        self._str_to_int: dict[str, int] = {}
        self._int_to_str: dict[int, str] = {}
        self._next_id: int = 0
        self._dirty: bool = False

    # ── ID helpers ───────────────────────────────────────────────────────────

    def _get_or_alloc(self, node_id: str) -> int:
        if node_id not in self._str_to_int:
            fid = self._next_id
            self._next_id += 1
            self._str_to_int[node_id] = fid
            self._int_to_str[fid] = node_id
        return self._str_to_int[node_id]

    # ── Public API ───────────────────────────────────────────────────────────

    def add(self, node_id: str, vec: np.ndarray) -> None:
        fid = self._get_or_alloc(node_id)
        v = vec.astype(np.float32).reshape(1, -1)
        ids = np.array([fid], dtype=np.int64)
        self._index.add_with_ids(v, ids)
        self._dirty = True

    def add_batch(self, items: list[tuple[str, np.ndarray]]) -> None:
        if not items:
            return
        vecs = np.stack([v.astype(np.float32) for _, v in items])
        ids = np.array(
            [self._get_or_alloc(nid) for nid, _ in items], dtype=np.int64
        )
        self._index.add_with_ids(vecs, ids)
        self._dirty = True

    def remove(self, node_ids: list[str]) -> None:
        fids = [self._str_to_int[nid] for nid in node_ids if nid in self._str_to_int]
        if not fids:
            return
        id_selector = faiss.IDSelectorBatch(np.array(fids, dtype=np.int64))
        self._index.remove_ids(id_selector)
        for nid in node_ids:
            fid = self._str_to_int.pop(nid, None)
            if fid is not None:
                self._int_to_str.pop(fid, None)
        self._dirty = True

    def search(self, query: np.ndarray, k: int) -> list[tuple[str, float]]:
        if self._index.ntotal == 0:
            return []
        k = min(k, self._index.ntotal)
        q = query.astype(np.float32).reshape(1, -1)
        scores, ids = self._index.search(q, k)
        results = []
        for score, fid in zip(scores[0], ids[0]):
            if fid == -1:
                continue
            nid = self._int_to_str.get(int(fid))
            if nid:
                results.append((nid, float(score)))
        return results

    def save(self, path: str | None = None) -> None:
        p = path or self._path
        if not p:
            return
        faiss.write_index(self._index, p)
        # save mapping alongside index
        import json, pathlib
        meta_path = pathlib.Path(p).with_suffix(".meta.json")
        meta_path.write_text(
            json.dumps({
                "str_to_int": self._str_to_int,
                "next_id": self._next_id,
            })
        )
        self._dirty = False

    def save_if_dirty(self, path: str | None = None) -> None:
        """Save only if the index has been modified since the last save."""
        if self._dirty:
            self.save(path)

    def load_or_create(self, path: str | None = None) -> None:
        import json, pathlib
        p = path or self._path
        if not p:
            return
        fp = pathlib.Path(p)
        meta_path = fp.with_suffix(".meta.json")
        if fp.exists() and meta_path.exists():
            try:
                self._index = faiss.read_index(str(fp))
                meta = json.loads(meta_path.read_text())
                self._str_to_int = {k: int(v) for k, v in meta["str_to_int"].items()}
                self._int_to_str = {int(v): k for k, v in meta["str_to_int"].items()}
                self._next_id = int(meta["next_id"])
                logger.info("Loaded FAISS index from %s (%d vectors)", fp, self._index.ntotal)
                return
            except Exception as e:
                logger.warning("Failed to load FAISS index (%s), rebuilding", e)
        # start fresh
        self._index = faiss.IndexIDMap(faiss.IndexFlatIP(self._dim))

    def rebuild_from_db_rows(self, rows: list[dict]) -> None:
        """Rows should have node_id + embedding (bytes)."""
        from .embedding import blob_to_ndarray
        items = []
        for row in rows:
            if row.get("embedding"):
                vec = blob_to_ndarray(row["embedding"])
                items.append((row["node_id"], vec))
        if items:
            self.add_batch(items)
            logger.info("Rebuilt FAISS index with %d vectors", len(items))

    @property
    def size(self) -> int:
        return self._index.ntotal
