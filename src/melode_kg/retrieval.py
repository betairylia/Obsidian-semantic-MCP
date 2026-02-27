from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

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
    is_leaf: bool
    is_root: bool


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

        # 4. Fresh boost
        if fresh_boost:
            now = time.time()
            halflife_sec = self._rcfg.fresh_halflife_hours * 3600
            decay_const = math.log(2) / halflife_sec

            for nid in list(candidate_set.keys()):
                node = self._db.get_node(nid)
                if node:
                    age_sec = now - node["created_at"]
                    boost = self._rcfg.fresh_boost_weight * math.exp(-decay_const * age_sec)
                    candidate_set[nid] = candidate_set[nid] + boost

        # 5. Rank and dedupe
        ranked = sorted(candidate_set.items(), key=lambda x: x[1], reverse=True)

        # 6. Build advertisements
        ads: list[Advertisement] = []
        for nid, score in ranked[:k]:
            node = self._db.get_node(nid)
            if not node:
                continue
            ads.append(
                Advertisement(
                    node_id=nid,
                    description=node.get("description") or node["content"][:200],
                    score=score,
                    is_leaf=bool(node["is_leaf"]),
                    is_root=bool(node["is_root"]),
                )
            )

        # Log access
        self._db.log_access(session_id, f"query:{prompt[:50]}", "jump")

        return ads

    async def get_node_detail(
        self,
        node_id: str,
        session_id: str = "default",
    ) -> dict:
        node = self._db.get_node(node_id)
        if not node:
            return {"error": f"Node {node_id} not found"}

        # Log access
        self._db.log_access(session_id, node_id, "traverse")
        self._db.touch_node(node_id)

        # Get neighbor advertisements
        neighbors = self._edge_cache.get_neighbors(node_id, top_k=self._rcfg.default_k)
        neighbor_ads: list[Advertisement] = []
        for n_id, weight in neighbors:
            n_node = self._db.get_node(n_id)
            if n_node:
                neighbor_ads.append(
                    Advertisement(
                        node_id=n_id,
                        description=n_node.get("description") or n_node["content"][:200],
                        score=weight,
                        is_leaf=bool(n_node["is_leaf"]),
                        is_root=bool(n_node["is_root"]),
                    )
                )

        # Get children advertisements
        children = self._db.get_children(node_id)
        children_ads: list[Advertisement] = []
        for child in children:
            children_ads.append(
                Advertisement(
                    node_id=child["node_id"],
                    description=child.get("description") or child["content"][:200],
                    score=1.0,
                    is_leaf=bool(child["is_leaf"]),
                    is_root=bool(child["is_root"]),
                )
            )

        return {
            "node_id": node_id,
            "content": node["content"],
            "description": node.get("description", ""),
            "is_leaf": bool(node["is_leaf"]),
            "is_root": bool(node["is_root"]),
            "parent_id": node.get("parent_id"),
            "neighbors": [
                {"node_id": a.node_id, "description": a.description, "score": a.score}
                for a in neighbor_ads
            ],
            "children": [
                {"node_id": a.node_id, "description": a.description}
                for a in children_ads
            ],
        }

    async def get_file_path(self, node_id: str) -> str | None:
        node = self._db.get_node(node_id)
        if not node:
            return None
        doc = self._db.get_document(node["doc_id"])
        if not doc:
            return None
        return doc["file_path"]
