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


class EmbeddingClient:
    """Async Ollama embedding + description client."""

    def __init__(self, cfg: AppConfig):
        self._base = cfg.embedding.ollama_url.rstrip("/")
        self._embed_model = cfg.embedding.embed_model
        self._gen_model = cfg.embedding.generate_model
        self._dim = cfg.embedding.embed_dim
        self._client = httpx.AsyncClient(timeout=60.0)

    async def embed(self, text: str) -> np.ndarray:
        resp = await self._client.post(
            f"{self._base}/api/embed",
            json={"model": self._embed_model, "input": text},
        )
        resp.raise_for_status()
        data = resp.json()
        vec = np.array(data["embeddings"][0], dtype=np.float32)
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec = vec / norm
        return vec

    async def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return await asyncio.gather(*[self.embed(t) for t in texts])

    async def describe(self, text: str) -> str:
        prompt = (
            "Summarize the following text in exactly one concise sentence "
            "suitable as a short advertisement:\n\n" + text[:4000]
        )
        resp = await self._client.post(
            f"{self._base}/api/generate",
            json={"model": self._gen_model, "prompt": prompt, "stream": False},
        )
        resp.raise_for_status()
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

    def add_batch(self, items: list[tuple[str, np.ndarray]]) -> None:
        if not items:
            return
        vecs = np.stack([v.astype(np.float32) for _, v in items])
        ids = np.array(
            [self._get_or_alloc(nid) for nid, _ in items], dtype=np.int64
        )
        self._index.add_with_ids(vecs, ids)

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
