from __future__ import annotations

import hashlib
import logging
import os
import re
import uuid
from pathlib import Path

import numpy as np

from .chunker import Chunker, ChunkNode
from .config import AppConfig
from .db import Database
from .edge_cache import EdgeCache
from .embedding import EmbeddingClient, VectorIndex

logger = logging.getLogger(__name__)

# Matches [[name]], [[name|alias]], [[name#heading]], [[name#heading|alias]]
_OBSIDIAN_REF_RE = re.compile(r"\[\[([^\]|#]+?)(?:#([^\]|]+?))?(?:\|([^\]]+?))?\]\]")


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

        # Collect references from leaf nodes (in memory)
        node_refs = self._collect_references(all_nodes)

        # Resolve references against already-ingested docs
        unique_refs: set[tuple[str, str]] = set()
        for refs in node_refs.values():
            unique_refs.update(refs)
        resolved = self._resolve_unique_refs(unique_refs) if unique_refs else {}

        # Update display_content for leaf nodes with resolved references
        if resolved:
            self._update_display_content_with_refs(all_nodes, resolved)
            logger.info("Resolved %d references in doc %s", len(resolved), doc_id)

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
                parent_id=node.parent_id,
                child_order=node.child_order,
                heading_level=node.heading_level,
            )

        self._db.commit()

        # Now that nodes exist in DB, store raw references and create node_links
        if node_refs:
            self._persist_raw_references(node_refs)
            self._create_node_links(node_refs, resolved)
            self._db.commit()
            # Immediately update edge_cache for live watcher (single-doc ingestion)
            if self._edge_cache and resolved:
                for nid, refs in node_refs.items():
                    for ref_name, ref_heading in refs:
                        key = (ref_name, ref_heading)
                        if key in resolved:
                            target_nid, _ = resolved[key]
                            self._edge_cache.add_link(nid, target_nid)

        # Add to vector index
        vector_items = [
            (node.node_id, embeddings[node.node_id])
            for node in all_nodes
            if node.node_id in embeddings
        ]
        self._index.add_batch(vector_items)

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
        node_ids = await self.ingest_text(text, doc_id, str(fp), mtime, content_hash)

        # Repair links FROM other docs pointing TO this file.
        # Their node_links rows were CASCADE-deleted when old nodes were removed;
        # re-create them pointing to the new node IDs.
        self.resolve_incoming_references(str(fp))

        return node_ids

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

    # ── Reference parsing & resolution ────────────────────────────────────

    @staticmethod
    def _parse_references(text: str) -> list[tuple[str, str]]:
        """Extract (ref_name, ref_heading) pairs from text."""
        refs: list[tuple[str, str]] = []
        for m in _OBSIDIAN_REF_RE.finditer(text):
            ref_name = m.group(1).strip()
            ref_heading = (m.group(2) or "").strip()
            refs.append((ref_name, ref_heading))
        return refs

    @staticmethod
    def _collect_references(all_nodes: list[ChunkNode]) -> dict[str, set[tuple[str, str]]]:
        """Collect references from leaf nodes and propagate to ancestors.

        Returns {node_id: {(ref_name, ref_heading), ...}} for all containing nodes.
        """
        node_refs: dict[str, set[tuple[str, str]]] = {}
        for node in all_nodes:
            if node.is_leaf:
                refs = IngestPipeline._parse_references(node.content)
                if refs:
                    node_refs[node.node_id] = set(refs)

        # Build parent->children map
        children_map: dict[str, list[str]] = {}
        for node in all_nodes:
            if node.parent_id:
                children_map.setdefault(node.parent_id, []).append(node.node_id)

        # Propagate bottom-up (all_nodes is leaf-first, parents later)
        for node in reversed(all_nodes):
            child_ids = children_map.get(node.node_id, [])
            for cid in child_ids:
                if cid in node_refs:
                    node_refs.setdefault(node.node_id, set()).update(node_refs[cid])

        return node_refs

    def _persist_raw_references(self, node_refs: dict[str, set[tuple[str, str]]]) -> None:
        """Store collected references into DB (nodes must already be persisted)."""
        for node_id, refs in node_refs.items():
            for ref_name, ref_heading in refs:
                self._db.insert_raw_reference(node_id, ref_name, ref_heading)

    def _update_display_content_with_refs(
        self,
        all_nodes: list[ChunkNode],
        resolved: dict[tuple[str, str], tuple[str, str]],
    ) -> None:
        """Update display_content for leaf nodes with resolved node_id references.

        resolved: {(ref_name, ref_heading): (target_node_id, target_name)}
        """
        for node in all_nodes:
            if not node.is_leaf:
                continue
            new_display = node.display_content
            for m in _OBSIDIAN_REF_RE.finditer(node.content):
                ref_name = m.group(1).strip()
                ref_heading = (m.group(2) or "").strip()
                key = (ref_name, ref_heading)
                if key in resolved:
                    target_nid, _ = resolved[key]
                    short_id = target_nid[:8]
                    # Build replacement: insert node_id before alias or at end
                    original = m.group(0)
                    if ref_heading and m.group(3):
                        replacement = f"[[{ref_name}#{ref_heading} ({short_id})|{m.group(3)}]]"
                    elif ref_heading:
                        replacement = f"[[{ref_name}#{ref_heading} ({short_id})]]"
                    elif m.group(3):
                        replacement = f"[[{ref_name} ({short_id})|{m.group(3)}]]"
                    else:
                        replacement = f"[[{ref_name} ({short_id})]]"
                    new_display = new_display.replace(original, replacement, 1)
            node.display_content = new_display

    def _resolve_unique_refs(
        self, unique_refs: set[tuple[str, str]]
    ) -> dict[tuple[str, str], tuple[str, str]]:
        """Resolve a set of (ref_name, ref_heading) to (target_node_id, target_name)."""
        resolved: dict[tuple[str, str], tuple[str, str]] = {}
        for ref_name, ref_heading in unique_refs:
            filename = f"{ref_name}.md"
            target_doc = self._db.find_doc_by_filename(filename)
            if not target_doc:
                continue

            if ref_heading:
                target_node = self._db.find_node_by_heading_in_doc(
                    target_doc["doc_id"], ref_heading
                )
                if target_node:
                    resolved[(ref_name, ref_heading)] = (target_node["node_id"], ref_name)
                    continue

            root = self._db.get_root_node_for_doc(target_doc["doc_id"])
            if root:
                resolved[(ref_name, ref_heading)] = (root["node_id"], ref_name)
        return resolved

    def _create_node_links(
        self,
        node_refs: dict[str, set[tuple[str, str]]],
        resolved: dict[tuple[str, str], tuple[str, str]],
    ) -> None:
        """Create node_links in DB for resolved references.

        source_id = referencing node, target_id = referenced node (directed).
        The edge_cache is updated separately via load_links_from_db().
        """
        for nid, refs in node_refs.items():
            for ref_name, ref_heading in refs:
                key = (ref_name, ref_heading)
                if key in resolved:
                    target_nid, _ = resolved[key]
                    self._db.insert_node_link(nid, target_nid)

    def _resolve_and_link_doc(self, doc_id: str) -> int:
        """Resolve raw_references for one doc → create node_links + update display_content.

        Does NOT delete existing links — caller must handle cleanup.
        Returns the number of links created.
        """
        doc_nodes = self._db.get_nodes_by_doc(doc_id)
        node_ids = [n["node_id"] for n in doc_nodes]

        # Gather raw_references for this doc's nodes
        refs_by_node: dict[str, set[tuple[str, str]]] = {}
        for nid in node_ids:
            db_refs = self._db.get_raw_references_by_node(nid)
            if db_refs:
                refs_by_node[nid] = {(r["ref_name"], r["ref_heading"]) for r in db_refs}

        if not refs_by_node:
            return 0

        # Collect unique refs and resolve
        unique_refs: set[tuple[str, str]] = set()
        for refs in refs_by_node.values():
            unique_refs.update(refs)

        resolved = self._resolve_unique_refs(unique_refs)
        if not resolved:
            return 0

        # Create node_links
        self._create_node_links(refs_by_node, resolved)

        # Update display_content in DB for leaf nodes
        for node in doc_nodes:
            if not node["is_leaf"]:
                continue
            content = node["content"]
            new_content = content
            for m in _OBSIDIAN_REF_RE.finditer(content):
                ref_name = m.group(1).strip()
                ref_heading = (m.group(2) or "").strip()
                key = (ref_name, ref_heading)
                if key in resolved:
                    target_nid, _ = resolved[key]
                    short_id = target_nid[:8]
                    original = m.group(0)
                    if ref_heading and m.group(3):
                        replacement = f"[[{ref_name}#{ref_heading} ({short_id})|{m.group(3)}]]"
                    elif ref_heading:
                        replacement = f"[[{ref_name}#{ref_heading} ({short_id})]]"
                    elif m.group(3):
                        replacement = f"[[{ref_name} ({short_id})|{m.group(3)}]]"
                    else:
                        replacement = f"[[{ref_name} ({short_id})]]"
                    new_content = new_content.replace(original, replacement, 1)
            if new_content != content:
                self._db.conn.execute(
                    "UPDATE nodes SET content = ? WHERE node_id = ?",
                    (new_content, node["node_id"]),
                )

        return sum(1 for nid, refs in refs_by_node.items()
                   for r in refs if r in resolved)

    def resolve_all_references(self) -> None:
        """Rebuild ALL node_links from raw_references (clean-slate).

        raw_references are the source of truth; node_links are derived.
        Called once at startup after all files are scanned.
        After calling, use edge_cache.load_links_from_db() to reload cache.
        """
        # One DELETE — wipe all derived links and rebuild
        self._db.conn.execute("DELETE FROM node_links")
        self._db.commit()

        docs = self._db.list_documents()
        total_links = 0
        for doc in docs:
            total_links += self._resolve_and_link_doc(doc["doc_id"])
        self._db.commit()
        if total_links:
            logger.info("Resolved %d reference links across %d documents",
                        total_links, len(docs))

    def resolve_incoming_references(self, file_path: str) -> None:
        """After re-ingesting a file, repair links from OTHER docs that reference it.

        When B.md is re-ingested its nodes get new IDs.  ON DELETE CASCADE
        already removed the old node_links rows pointing to old B nodes.
        This method finds every raw_reference whose ref_name matches B and
        re-creates the node_link to the new B node.
        """
        stem = Path(file_path).stem  # "topic_B" from "/vault/topic_B.md"

        incoming = self._db.get_raw_references_by_target(stem)
        if not incoming:
            return

        # Resolve each incoming reference against current DB state
        created = 0
        for ref in incoming:
            resolved = self._resolve_unique_refs(
                {(ref["ref_name"], ref["ref_heading"])}
            )
            for key, (target_nid, _) in resolved.items():
                self._db.insert_node_link(ref["node_id"], target_nid)
                if self._edge_cache:
                    self._edge_cache.add_link(ref["node_id"], target_nid)
                created += 1

        if created:
            self._db.commit()
            logger.info("Repaired %d incoming links to %s", created, stem)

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
