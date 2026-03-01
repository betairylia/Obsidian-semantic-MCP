from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .db import Database

logger = logging.getLogger(__name__)


class EdgeCache:
    """
    In-memory edge weight cache with background dirty-flush to DB.

    Keys are canonical: (min(s,t), max(s,t)) for symmetry.
    Weights are single floats.
    """

    def __init__(self, db: "Database", flush_interval: float = 30.0):
        self._db = db
        self._flush_interval = flush_interval
        self._cache: dict[tuple[str, str], float] = {}
        self._adj: dict[str, dict[str, float]] = {}  # node_id -> {neighbor_id: weight}
        self._dirty: set[tuple[str, str]] = set()
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._flush_loop, daemon=True)

    @staticmethod
    def _key(s: str, t: str) -> tuple[str, str]:
        return (min(s, t), max(s, t))

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._thread.join(timeout=self._flush_interval + 5)
        self.flush_to_db()

    def _adj_set(self, s: str, t: str, weight: float) -> None:
        """Update adjacency index for both directions. Must hold _lock."""
        self._adj.setdefault(s, {})[t] = weight
        self._adj.setdefault(t, {})[s] = weight

    def load_from_db(self) -> None:
        edges = self._db.get_all_edges()
        with self._lock:
            self._adj.clear()
            for e in edges:
                key = self._key(e["source_id"], e["target_id"])
                w = e["weight"]
                self._cache[key] = w
                self._adj_set(e["source_id"], e["target_id"], w)
        logger.info("Loaded %d edges from DB into cache", len(edges))

    def get(self, s: str, t: str) -> float:
        key = self._key(s, t)
        with self._lock:
            return self._cache.get(key, 0.0)

    def set(self, s: str, t: str, weight: float) -> None:
        key = self._key(s, t)
        with self._lock:
            self._cache[key] = weight
            self._adj_set(s, t, weight)
            self._dirty.add(key)

    def get_neighbors(self, node_id: str, top_k: int = 20) -> list[tuple[str, float]]:
        """Return top_k neighbors by weight for a node. O(degree) via adjacency index."""
        with self._lock:
            adj = self._adj.get(node_id)
            if not adj:
                return []
            neighbors = list(adj.items())
        neighbors.sort(key=lambda x: x[1], reverse=True)
        return neighbors[:top_k]

    def get_all_neighbor_ids(self, node_id: str) -> list[str]:
        with self._lock:
            adj = self._adj.get(node_id)
            return list(adj.keys()) if adj else []

    def remove_node(self, node_id: str) -> None:
        """Remove all edges involving node_id from the in-memory cache."""
        with self._lock:
            # Get all neighbors from adjacency index
            neighbor_ids = list(self._adj.pop(node_id, {}).keys())
            # Remove this node from each neighbor's adjacency list
            for nid in neighbor_ids:
                adj = self._adj.get(nid)
                if adj:
                    adj.pop(node_id, None)
                    if not adj:
                        del self._adj[nid]
                # Remove the canonical cache entry
                key = self._key(node_id, nid)
                self._cache.pop(key, None)
                self._dirty.discard(key)

    def flush_to_db(self) -> None:
        import sqlite3

        with self._lock:
            dirty_snapshot = list(self._dirty)
            self._dirty.clear()

        if not dirty_snapshot:
            return

        flushed = 0
        stale = 0
        for key in dirty_snapshot:
            with self._lock:
                weight = self._cache.get(key)
            if weight is None:
                continue
            try:
                self._db.upsert_edge(key[0], key[1], weight)
                flushed += 1
            except sqlite3.IntegrityError:
                # Node(s) were deleted between snapshot and flush; drop stale entry
                with self._lock:
                    self._cache.pop(key, None)
                stale += 1

        self._db.commit()
        if stale:
            logger.debug("Flushed %d edges to DB, dropped %d stale (node deleted)", flushed, stale)
        else:
            logger.debug("Flushed %d dirty edges to DB", flushed)

    def _flush_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._flush_interval):
            try:
                self.flush_to_db()
            except Exception as e:
                logger.error("Edge cache flush error: %s", e)
