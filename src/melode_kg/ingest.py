from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

import numpy as np

from .chunker import Chunker, ChunkNode
from .config import AppConfig
from .db import Database
from .edge_cache import EdgeCache
from .embedding import EmbeddingClient, VectorIndex, ndarray_to_blob

logger = logging.getLogger(__name__)


def _doc_id_from_path(file_path: str) -> str:
    return hashlib.sha1(file_path.encode()).hexdigest()


class IngestPipeline:
    def __init__(self, cfg: AppConfig, db: Database, index: VectorIndex, embed_client: EmbeddingClient, edge_cache: EdgeCache | None = None):
        self._cfg = cfg
        self._db = db
        self._index = index
        self._embed = embed_client
        self._edge_cache = edge_cache
        self._chunker = Chunker(cfg)

    async def ingest_text(
        self,
        text: str,
        doc_id: str,
        file_path: str = "",
        file_mtime: float = 0.0,
        content_hash: str = "",
    ) -> list[str]:
        """Ingest raw text. Returns list of node_ids created."""
        # Remove old nodes for this doc
        await self.delete_document(doc_id)

        # Register document
        if not content_hash:
            content_hash = hashlib.sha256(text.encode()).hexdigest()
        self._db.upsert_document(doc_id, file_path, file_mtime, content_hash)

        # Chunk
        chunk_nodes = self._chunker.chunk_document(doc_id, text)
        logger.info("Chunked doc %s into %d nodes", doc_id, len(chunk_nodes))

        # Embed leaf nodes first (non-leaf embeddings = avg of children)
        leaf_nodes = [n for n in chunk_nodes if n.is_leaf]
        non_leaf_nodes = [n for n in chunk_nodes if not n.is_leaf]

        # Embed leaves — single batch request
        leaf_embeddings: dict[str, np.ndarray] = {}
        try:
            vecs = await self._embed.embed_batch([n.content for n in leaf_nodes])
            for node, vec in zip(leaf_nodes, vecs):
                leaf_embeddings[node.node_id] = vec
        except Exception as e:
            logger.warning("Batch embedding failed, falling back to individual: %s", e)
            for node in leaf_nodes:
                try:
                    vec = await self._embed.embed(node.content)
                    leaf_embeddings[node.node_id] = vec
                except Exception as e2:
                    logger.warning("Embedding failed for node %s: %s", node.node_id, e2)
                    leaf_embeddings[node.node_id] = np.zeros(self._cfg.embedding.embed_dim, dtype=np.float32)

        # Generate descriptions for leaves
        leaf_descriptions: dict[str, str] = {}
        for node in leaf_nodes:
            try:
                desc = await self._embed.describe(node.content)
                leaf_descriptions[node.node_id] = desc
            except Exception as e:
                logger.warning("Description failed for node %s: %s", node.node_id, e)
                leaf_descriptions[node.node_id] = node.content[:200]

        # Compute non-leaf embeddings (avg of children recursively)
        all_embeddings: dict[str, np.ndarray] = dict(leaf_embeddings)
        # Process non-leaf nodes in order (children before parents)
        for node in non_leaf_nodes:
            child_vecs = [
                all_embeddings[c.node_id]
                for c in node.children
                if c.node_id in all_embeddings
            ]
            if child_vecs:
                avg = np.mean(child_vecs, axis=0).astype(np.float32)
                norm = np.linalg.norm(avg)
                if norm > 0:
                    avg = avg / norm
                all_embeddings[node.node_id] = avg
            else:
                all_embeddings[node.node_id] = np.zeros(self._cfg.embedding.embed_dim, dtype=np.float32)

        # Generate content and descriptions for non-leaf nodes
        # content = numbered list of children descriptions
        # description = LLM-summarized from that content
        all_descriptions: dict[str, str] = dict(leaf_descriptions)
        non_leaf_contents: dict[str, str] = {}
        for node in non_leaf_nodes:
            child_descs = [
                all_descriptions.get(c.node_id, "")
                for c in node.children
            ]
            numbered = "\n".join(
                f"{i+1}. {d}" for i, d in enumerate(child_descs) if d
            )
            non_leaf_contents[node.node_id] = numbered
            # LLM-summarize the concatenated children descriptions
            try:
                desc = await self._embed.describe(numbered)
                all_descriptions[node.node_id] = desc
            except Exception as e:
                logger.warning("Summary description failed for node %s: %s", node.node_id, e)
                all_descriptions[node.node_id] = numbered[:200]

        # Persist to DB — insert parents before children to satisfy FK constraint
        # chunk_document returns [leaves..., intermediates..., root]; reversed = parents first
        for node in reversed(chunk_nodes):
            # Non-leaf nodes use the numbered children descriptions as content
            content = non_leaf_contents.get(node.node_id, node.content) if not node.is_leaf else node.content
            self._db.insert_node(
                node_id=node.node_id,
                doc_id=node.doc_id,
                content=content,
                token_count=node.token_count,
                is_leaf=node.is_leaf,
                is_root=node.is_root,
                description=all_descriptions.get(node.node_id, ""),
                embedding=ndarray_to_blob(all_embeddings[node.node_id]),
                parent_id=node.parent_id,
                child_order=node.child_order,
                heading_level=node.heading_level,
            )

        self._db.commit()

        # Add to FAISS
        faiss_items = [
            (node.node_id, all_embeddings[node.node_id])
            for node in chunk_nodes
            if node.node_id in all_embeddings
        ]
        self._index.add_batch(faiss_items)
        # Index is marked dirty; periodic save_if_dirty() or shutdown will persist

        return [n.node_id for n in chunk_nodes]

    async def ingest_file(self, file_path: str | Path) -> list[str]:
        """Ingest a markdown file from disk."""
        fp = Path(file_path)
        if not fp.exists():
            raise FileNotFoundError(fp)

        doc_id = _doc_id_from_path(str(fp))
        mtime = fp.stat().st_mtime
        text = fp.read_text(encoding="utf-8", errors="replace")
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        return await self.ingest_text(text, doc_id, str(fp), mtime, content_hash)

    async def delete_document(self, doc_id: str) -> None:
        """Remove all nodes (and edges) for a document."""
        node_ids = self._db.delete_nodes_by_doc(doc_id)
        if node_ids:
            self._index.remove(node_ids)
            # Purge stale edges from in-memory cache
            if self._edge_cache:
                for nid in node_ids:
                    self._edge_cache.remove_node(nid)
            logger.info("Removed %d nodes for doc %s", len(node_ids), doc_id)
        self._db.delete_document(doc_id)
        self._db.commit()

    async def delete_file(self, file_path: str | Path) -> None:
        doc_id = _doc_id_from_path(str(file_path))
        await self.delete_document(doc_id)

    def file_needs_reingestion(self, file_path: str | Path) -> bool:
        fp = Path(file_path)
        doc_id = _doc_id_from_path(str(fp))
        doc = self._db.get_document(doc_id)
        if not doc:
            return True
        if not fp.exists():
            return False
        # Fast path: mtime unchanged means no change
        if fp.stat().st_mtime <= doc["file_mtime"]:
            return False
        # Mtime changed — check content hash to avoid re-embedding on touch
        text = fp.read_text(encoding="utf-8", errors="replace")
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        stored_hash = doc.get("content_hash", "")
        return content_hash != stored_hash
