from __future__ import annotations

import hashlib
import logging
import os
import uuid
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

        # Build summary hierarchy recursively
        all_nodes: list[ChunkNode] = []
        embeddings: dict[str, np.ndarray] = {}
        descriptions: dict[str, str] = {}

        root = await self._internal_ingest_text(
            doc_id = doc_id,
            display_text = text,
            text = text,
            unsplitted_immediate_children = [],
            nodes = all_nodes,
            embeddings = embeddings,
            descriptions = descriptions,
            is_leaf = True
        )
        root.is_root = True

        # Persist to DB — reversed so parents come before children (FK constraint)
        for node in reversed(all_nodes):
            self._db.insert_node(
                node_id=node.node_id,
                doc_id=node.doc_id,
                content=node.display_content,
                token_count=node.token_count,
                is_leaf=node.is_leaf,
                is_root=node.is_root,
                description=descriptions.get(node.node_id, ""),
                embedding=ndarray_to_blob(embeddings[node.node_id]),
                parent_id=node.parent_id,
                child_order=node.child_order,
                heading_level=node.heading_level,
            )

        self._db.commit()

        # Add to FAISS
        faiss_items = [
            (node.node_id, embeddings[node.node_id])
            for node in all_nodes
            if node.node_id in embeddings
        ]
        self._index.add_batch(faiss_items)
        # Index is marked dirty; periodic save_if_dirty() or shutdown will persist

        return [n.node_id for n in all_nodes]

    async def _internal_ingest_text(
        self,
        doc_id: str,
        display_text: str,
        text: str,
        unsplitted_immediate_children: list[ChunkNode],
        nodes: list[ChunkNode],
        embeddings: dict[str, np.ndarray],
        descriptions: dict[str, str],
        is_leaf: bool = False,
    ) -> ChunkNode:

        # Chunk into children
        if is_leaf:
            children_nodes = self._chunker.chunk_document(doc_id, text, is_leaf)
            logger.info("Chunked doc %s into %d nodes:", doc_id, len(children_nodes))
        else:
            children_nodes = self._chunker.chunk_summaries(doc_id, display_text, text, unsplitted_immediate_children)
            logger.info("Chunked summary of %s into %d nodes:", doc_id, len(children_nodes))

            # Link children
            for child in children_nodes:
                for i, cc in enumerate(child.children):
                    cc.parent_id = child.node_id
                    cc.child_order = i

        # Embed children — single batch request
        try:
            vecs = await self._embed.embed_batch([n.content for n in children_nodes])
            for node, vec in zip(children_nodes, vecs):
                embeddings[node.node_id] = vec
        except Exception as e:
            logger.warning("Batch embedding failed, falling back to individual: %s", e)
            for node in children_nodes:
                try:
                    vec = await self._embed.embed(node.content)
                    embeddings[node.node_id] = vec
                except Exception as e2:
                    logger.warning("Embedding failed for node %s: %s", node.node_id, e2)
                    embeddings[node.node_id] = np.zeros(self._cfg.embedding.embed_dim, dtype=np.float32)

        # Describe children
        for node in children_nodes:
            try:
                desc = await self._embed.describe(node.content)
                descriptions[node.node_id] = ' '.join(desc.split()) # Remove any redundant line breaks / white spaces
            except Exception as e:
                logger.warning("Description failed for node %s: %s", node.node_id, e)
                descriptions[node.node_id] = node.content[:200]
            
            logger.info("> %s" % descriptions[node.node_id])

        # Append nodes
        nodes.extend(children_nodes)

        # Check if this is the root
        if(len(children_nodes) <= 1):
            return children_nodes[0]
        
        # Else, go recursion
        return await self._internal_ingest_text(
            doc_id = doc_id,
            display_text = "\n".join(f"[{n.node_id[:8]}] {i+1}. {descriptions[n.node_id]}" for i, n in enumerate(children_nodes)),
            text = "\n".join(f"{i+1}. {descriptions[n.node_id]}" for i, n in enumerate(children_nodes)),
            unsplitted_immediate_children = children_nodes,
            nodes = nodes,
            embeddings = embeddings,
            descriptions = descriptions,
            is_leaf = False
        )

    async def ingest_file(self, file_path: str | Path) -> list[str]:
        """ingest a markdown file from disk."""
        fp = Path(file_path)
        if not fp.exists():
            raise FileNotFoundError(fp)

        doc_id = _doc_id_from_path(str(fp))
        mtime = fp.stat().st_mtime
        text = fp.read_text(encoding="utf-8", errors="replace")
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        return await self.ingest_text(text, doc_id, str(fp), mtime, content_hash)

    async def delete_document(self, doc_id: str) -> None:
        """remove all nodes (and edges) for a document."""
        node_ids = self._db.delete_nodes_by_doc(doc_id)
        if node_ids:
            self._index.remove(node_ids)
            # purge stale edges from in-memory cache
            if self._edge_cache:
                for nid in node_ids:
                    self._edge_cache.remove_node(nid)
            logger.info("removed %d nodes for doc %s", len(node_ids), doc_id)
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
        # fast path: mtime unchanged means no change
        if fp.stat().st_mtime <= doc["file_mtime"]:
            return False
        # mtime changed — check content hash to avoid re-embedding on touch
        text = fp.read_text(encoding="utf-8", errors="replace")
        content_hash = hashlib.sha256(text.encode()).hexdigest()
        stored_hash = doc.get("content_hash", "")
        return content_hash != stored_hash
