from __future__ import annotations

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
        candidates = self._index.search(q_vec, k=self._rcfg.faiss_candidates)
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

        # Log access for each returned result node
        for ad in ads:
            self._db.log_access(session_id, ad.node_id, "jump")

        return ads

    async def get_node_detail(
        self,
        node_id: str,
        session_id: str = "default",
        max_content_tokens: int | None = None,
    ) -> dict:
        node = self._db.get_node(node_id)
        if not node:
            return {"error": f"Node {node_id} not found"}

        # Log access
        self._db.log_access(session_id, node_id, "traverse")
        self._db.touch_node(node_id)

        # Content (optionally truncated)
        content = node["content"]
        if max_content_tokens and node.get("token_count", 0) > max_content_tokens:
            # Rough truncation: ~4 chars per token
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
        breadcrumb = self._db.get_breadcrumb(node_id)

        # Get neighbor advertisements — batch fetch
        neighbors = self._edge_cache.get_neighbors(node_id, top_k=self._rcfg.default_k)
        neighbor_nodes = self._db.get_nodes_batch([n_id for n_id, _ in neighbors])
        neighbor_list = []
        for n_id, weight in neighbors:
            n_node = neighbor_nodes.get(n_id)
            if n_node:
                desc = n_node.get("description") or n_node["content"][:200]
                if len(desc) > 100:
                    desc = desc[:97] + "..."
                neighbor_list.append({
                    "node_id": n_id,
                    "description": desc,
                    "score": round(weight, 4),
                    "type": _node_type(n_node),
                })

        # Get children advertisements
        children = self._db.get_children(node_id)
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
            "node_id": node_id,
            "type": _node_type(node),
            "content": content,
            "description": node.get("description", ""),
            "token_count": node.get("token_count", 0),
            "source": source,
            "breadcrumb": breadcrumb,
            "parent_id": node.get("parent_id"),
            "child_count": self._db.get_child_count(node_id),
            "sibling_count": self._db.get_sibling_count(node_id),
            "neighbors": neighbor_list,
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
