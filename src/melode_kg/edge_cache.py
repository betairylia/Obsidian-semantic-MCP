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

    def load_from_db(self) -> None:
        edges = self._db.get_all_edges()
        with self._lock:
            for e in edges:
                key = self._key(e["source_id"], e["target_id"])
                self._cache[key] = e["weight"]
        logger.info("Loaded %d edges from DB into cache", len(edges))

    def get(self, s: str, t: str) -> float:
        key = self._key(s, t)
        with self._lock:
            return self._cache.get(key, 0.0)

    def set(self, s: str, t: str, weight: float) -> None:
        key = self._key(s, t)
        with self._lock:
            self._cache[key] = weight
            self._dirty.add(key)

    def get_neighbors(self, node_id: str, top_k: int = 20) -> list[tuple[str, float]]:
        """Return top_k neighbors by weight for a node."""
        with self._lock:
            neighbors: list[tuple[str, float]] = []
            for (s, t), w in self._cache.items():
                if s == node_id:
                    neighbors.append((t, w))
                elif t == node_id:
                    neighbors.append((s, w))
            neighbors.sort(key=lambda x: x[1], reverse=True)
            return neighbors[:top_k]

    def get_all_neighbor_ids(self, node_id: str) -> list[str]:
        with self._lock:
            result = []
            for (s, t) in self._cache:
                if s == node_id:
                    result.append(t)
                elif t == node_id:
                    result.append(s)
            return result

    def flush_to_db(self) -> None:
        with self._lock:
            dirty_snapshot = list(self._dirty)
            self._dirty.clear()

        if not dirty_snapshot:
            return

        for key in dirty_snapshot:
            with self._lock:
                weight = self._cache.get(key)
            if weight is not None:
                self._db.upsert_edge(key[0], key[1], weight)

        self._db.commit()
        logger.debug("Flushed %d dirty edges to DB", len(dirty_snapshot))

    def _flush_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._flush_interval):
            try:
                self.flush_to_db()
            except Exception as e:
                logger.error("Edge cache flush error: %s", e)
