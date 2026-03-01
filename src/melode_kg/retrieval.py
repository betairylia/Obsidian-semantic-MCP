from __future__ import annotations

import heapq
import logging
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from .config import AppConfig
    from .db import Database
    from .edge_cache import EdgeCache
    from .embedding import EmbeddingClient, VectorIndex

logger = logging.getLogger(__name__)


@dataclass
class Advertisement:
    node_id: str
    description: str
    score: float
    type: str  # "document", "section", or "chunk"
    token_count: int = 0
    source: str = ""


def _node_type(node: dict[str, Any]) -> str:
    if node["is_root"]:
        return "document"
    if node["is_leaf"]:
        return "chunk"
    return "section"


class RetrievalEngine:
    def __init__(
        self,
        cfg: "AppConfig",
        db: "Database",
        index: "VectorIndex",
        embed: "EmbeddingClient",
        edge_cache: "EdgeCache",
    ):
        self._cfg = cfg
        self._db = db
        self._index = index
        self._embed = embed
        self._edge_cache = edge_cache
        self._rcfg = cfg.retrieval

    async def query(
        self,
        prompt: str,
        k: int | None = None,
        fresh_boost: bool = False,
        session_id: str = "default",
    ) -> list[Advertisement]:
        k = k or self._rcfg.default_k

        # 1. Embed query
        q_vec = await self._embed.embed(prompt)

        # 2. FAISS search → 3k candidates
        candidates = self._index.search(q_vec, k=self._rcfg.vector_candidates)
        candidate_set: dict[str, float] = {nid: score for nid, score in candidates}

        # 3. Expand via edge cache neighbors
        for nid in list(candidate_set.keys()):
            neighbors = self._edge_cache.get_neighbors(nid, top_k=5)
            for neighbor_id, edge_weight in neighbors:
                if neighbor_id not in candidate_set:
                    base_score = candidate_set[nid] * edge_weight
                    candidate_set[neighbor_id] = base_score

        # 4. Batch-fetch all candidate nodes once
        all_candidate_ids = list(candidate_set.keys())
        nodes_map = self._db.get_nodes_batch(all_candidate_ids)

        # Fresh boost
        if fresh_boost:
            now = time.time()
            halflife_sec = self._rcfg.fresh_halflife_hours * 3600
            decay_const = math.log(2) / halflife_sec

            for nid in all_candidate_ids:
                node = nodes_map.get(nid)
                if node:
                    age_sec = now - node["created_at"]
                    boost = self._rcfg.fresh_boost_weight * math.exp(-decay_const * age_sec)
                    candidate_set[nid] = candidate_set[nid] + boost

        # 5. Rank and dedupe
        ranked = sorted(candidate_set.items(), key=lambda x: x[1], reverse=True)

        # 6. Build advertisements
        ads: list[Advertisement] = []
        max_score = ranked[0][1] if ranked else 1.0
        if max_score <= 0:
            max_score = 1.0
        for nid, score in ranked[:k]:
            node = nodes_map.get(nid)
            if not node:
                continue
            desc = node.get("description") or node["content"][:200]
            if len(desc) > 150:
                desc = desc[:147] + "..."
            # Determine node type
            node_type = _node_type(node)
            # Get source file name
            source = ""
            doc = self._db.get_document(node["doc_id"])
            if doc and doc["file_path"]:
                source = Path(doc["file_path"]).name
            elif doc:
                source = "note"
            ads.append(
                Advertisement(
                    node_id=nid,
                    description=desc,
                    score=round(score / max_score, 4),
                    type=node_type,
                    token_count=node.get("token_count", 0),
                    source=source,
                )
            )

        return ads

    def get_related_nodes(self, node_id: str) -> list[tuple[str, float]]:
        """Compute multi-hop related nodes using Dijkstra max-product BFS.

        Score(target) = max over all paths of product of edge weights.
        w(A,B) = min(CUTOFF_HIGH, TRAINABLE * f(A,B) + LINK * link(A,B))
        """
        wcfg = self._cfg.weight
        cutoff = wcfg.score_cutoff
        top_k = wcfg.related_top_k

        best_score: dict[str, float] = {node_id: 1.0}
        # Max-heap via negation
        heap: list[tuple[float, str]] = [(-1.0, node_id)]
        visited: set[str] = set()

        while heap:
            neg_score, nid = heapq.heappop(heap)
            score = -neg_score

            if nid in visited:
                continue
            visited.add(nid)

            if score < cutoff:
                continue

            # Gather all neighbors: trained edges + structural links
            trained_neighbors = self._edge_cache.get_neighbors(nid, top_k=50)
            link_neighbors = self._edge_cache.get_link_neighbors(nid)

            all_neighbor_ids: set[str] = set()
            for n_id, _ in trained_neighbors:
                all_neighbor_ids.add(n_id)
            all_neighbor_ids.update(link_neighbors)

            for neighbor_id in all_neighbor_ids:
                if neighbor_id in visited:
                    continue

                # Combined weight
                f_ab = self._edge_cache.get(nid, neighbor_id)
                link_ab = 1.0 if self._edge_cache.has_link(nid, neighbor_id) else 0.0
                w = min(
                    wcfg.weight_cutoff_high,
                    wcfg.weight_trainable * f_ab + wcfg.weight_link * link_ab,
                )

                if w < cutoff:
                    continue  # Per-edge cutoff

                new_score = score * w
                if new_score < cutoff:
                    continue  # Path score cutoff

                if new_score > best_score.get(neighbor_id, 0.0):
                    best_score[neighbor_id] = new_score
                    heapq.heappush(heap, (-new_score, neighbor_id))

        # Remove start node from results
        best_score.pop(node_id, None)

        # Sort by score descending and take top_k
        related = sorted(best_score.items(), key=lambda x: -x[1])
        return related[:top_k]

    async def get_node_detail(
        self,
        node_id: str,
        session_id: str = "default",
        max_content_tokens: int | None = None,
    ) -> dict:
        node = self._db.get_node(node_id)
        if not node:
            return {"error": f"Node {node_id} not found"}

        # Resolve full node_id from prefix lookup
        full_node_id = node["node_id"]

        # Log access only on explicit view
        self._db.log_access(session_id, full_node_id)
        self._db.touch_node(full_node_id)

        # Content (optionally truncated)
        content = node["content"]
        if max_content_tokens and node.get("token_count", 0) > max_content_tokens:
            char_limit = max_content_tokens * 4
            content = content[:char_limit] + "\n...[truncated]"

        # Source file path
        source = ""
        doc = self._db.get_document(node["doc_id"])
        if doc and doc["file_path"]:
            source = doc["file_path"]
        elif doc:
            source = "note"

        # Breadcrumb
        breadcrumb = self._db.get_breadcrumb(full_node_id)

        # Get related nodes via multi-hop scoring
        related_raw = self.get_related_nodes(full_node_id)
        related_node_ids = [r_id for r_id, _ in related_raw]
        related_nodes_map = self._db.get_nodes_batch(related_node_ids)
        related_list = []
        for r_id, r_score in related_raw:
            r_node = related_nodes_map.get(r_id)
            if r_node:
                desc = r_node.get("description") or r_node["content"][:200]
                if len(desc) > 150:
                    desc = desc[:147] + "..."
                # Get source file name for this related node
                r_source = ""
                r_doc = self._db.get_document(r_node["doc_id"])
                if r_doc and r_doc["file_path"]:
                    r_source = Path(r_doc["file_path"]).name
                elif r_doc:
                    r_source = "note"
                related_list.append({
                    "node_id": r_id,
                    "description": desc,
                    "score": round(r_score, 4),
                    "type": _node_type(r_node),
                    "token_count": r_node.get("token_count", 0),
                    "source": r_source,
                })

        # Get children advertisements
        children = self._db.get_children(full_node_id)
        children_list = []
        for child in children:
            desc = child.get("description") or child["content"][:200]
            if len(desc) > 100:
                desc = desc[:97] + "..."
            children_list.append({
                "node_id": child["node_id"],
                "description": desc,
                "type": _node_type(child),
            })

        return {
            "node_id": full_node_id,
            "type": _node_type(node),
            "content": content,
            "description": node.get("description", ""),
            "token_count": node.get("token_count", 0),
            "source": source,
            "breadcrumb": breadcrumb,
            "parent_id": node.get("parent_id"),
            "child_count": self._db.get_child_count(full_node_id),
            "sibling_count": self._db.get_sibling_count(full_node_id),
            "related": related_list,
            "children": children_list,
        }

    async def get_file_path(self, node_id: str) -> str | None:
        node = self._db.get_node(node_id)
        if not node:
            return None
        doc = self._db.get_document(node["doc_id"])
        if not doc:
            return None
        return doc["file_path"]
