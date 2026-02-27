from __future__ import annotations

import asyncio
import collections
import logging
import math
import random
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .config import AppConfig
    from .db import Database
    from .edge_cache import EdgeCache
    from .embedding import EmbeddingClient, blob_to_ndarray
    from .weight_model import WeightModel

logger = logging.getLogger(__name__)


@dataclass
class TrainingSignal:
    node_a: str
    node_b: str
    delta_t: float  # seconds between accesses
    session_id: str


class SignalCollector:
    """Reads access_log and produces TrainingSignals from sequential accesses."""

    def __init__(self, db: "Database", max_delta_t: float = 300.0):
        self._db = db
        self._max_delta_t = max_delta_t
        self._last_processed_id = 0

    def collect(self) -> list[TrainingSignal]:
        rows = self._db.get_accesses_after(self._last_processed_id)
        if not rows:
            return []

        self._last_processed_id = rows[-1]["id"]

        # Group by session
        by_session: dict[str, list[dict]] = {}
        for row in rows:
            by_session.setdefault(row["session_id"], []).append(row)

        signals: list[TrainingSignal] = []
        for session_id, accesses in by_session.items():
            accesses.sort(key=lambda r: r["accessed_at"])
            for i in range(len(accesses) - 1):
                a = accesses[i]
                b = accesses[i + 1]
                delta_t = b["accessed_at"] - a["accessed_at"]
                if 0 < delta_t <= self._max_delta_t:
                    signals.append(
                        TrainingSignal(
                            node_a=a["node_id"],
                            node_b=b["node_id"],
                            delta_t=delta_t,
                            session_id=session_id,
                        )
                    )

        return signals


class Trainer:
    def __init__(
        self,
        cfg: "AppConfig",
        db: "Database",
        edge_cache: "EdgeCache",
        weight_model: "WeightModel",
    ):
        self._cfg = cfg
        self._db = db
        self._edge_cache = edge_cache
        self._model = weight_model
        self._collector = SignalCollector(db, cfg.trainer.max_delta_t)
        self._tau = cfg.trainer.tau
        self._neg_samples = cfg.trainer.neg_samples
        self._lambda_neg = cfg.trainer.lambda_neg
        self._mu_suppress = cfg.trainer.mu_suppress
        self._all_node_ids: list[str] = []
        self._embedding_cache: collections.OrderedDict[str, np.ndarray] = collections.OrderedDict()
        self._embedding_cache_max = 10_000

    def _refresh_node_ids(self) -> None:
        self._all_node_ids = self._db.get_all_node_ids()

    def _get_embedding(self, node_id: str) -> np.ndarray | None:
        if node_id in self._embedding_cache:
            self._embedding_cache.move_to_end(node_id)
            return self._embedding_cache[node_id]
        row = self._db.get_node(node_id)
        if not row or not row.get("embedding"):
            return None
        from .embedding import blob_to_ndarray
        vec = blob_to_ndarray(row["embedding"])
        self._embedding_cache[node_id] = vec
        if len(self._embedding_cache) > self._embedding_cache_max:
            self._embedding_cache.popitem(last=False)
        return vec

    def _stdp_strength(self, delta_t: float) -> float:
        return math.exp(-delta_t / self._tau)

    def train_once(self) -> int:
        """Process new signals and run one batch of training steps. Returns # signals."""
        signals = self._collector.collect()
        if not signals:
            return 0

        self._refresh_node_ids()
        all_ids = self._all_node_ids
        if len(all_ids) < 2:
            return 0

        trained = 0
        for sig in signals:
            ei = self._get_embedding(sig.node_a)
            ej = self._get_embedding(sig.node_b)
            if ei is None or ej is None:
                continue

            strength = self._stdp_strength(sig.delta_t)

            # Negative samples: random nodes
            neg_candidates = [n for n in all_ids if n not in (sig.node_a, sig.node_b)]
            neg_ids = random.sample(neg_candidates, min(self._neg_samples, len(neg_candidates)))
            neg_embeddings = [e for nid in neg_ids if (e := self._get_embedding(nid)) is not None]

            # Neighbor suppression: cached neighbors of node_a that weren't activated
            neighbor_ids = self._edge_cache.get_all_neighbor_ids(sig.node_a)
            sup_ids = [n for n in neighbor_ids if n != sig.node_b][:10]
            suppress_embeddings = [e for nid in sup_ids if (e := self._get_embedding(nid)) is not None]

            loss = self._model.train_step(
                ei=ei,
                ej=ej,
                strength=strength,
                neg_embeddings=neg_embeddings,
                suppress_embeddings=suppress_embeddings,
                lambda_neg=self._lambda_neg,
                mu_suppress=self._mu_suppress,
            )
            trained += 1

            # Update edge cache with new predicted weight
            new_weight = self._model.predict(ei, ej)
            self._edge_cache.set(sig.node_a, sig.node_b, new_weight)

        if trained:
            logger.info("Trained on %d signals", trained)

        return trained

    def recompute_cache_for_nodes(self, node_ids: list[str], top_k: int = 20) -> None:
        """Recompute edge weights for a set of nodes against their FAISS neighbors."""
        # Used to periodically refresh cache weights from model
        if not node_ids or not self._all_node_ids:
            return

        for nid in node_ids:
            ei = self._get_embedding(nid)
            if ei is None:
                continue
            neighbors = self._edge_cache.get_neighbors(nid, top_k=top_k)
            for neighbor_id, _ in neighbors:
                ej = self._get_embedding(neighbor_id)
                if ej is not None:
                    w = self._model.predict(ei, ej)
                    self._edge_cache.set(nid, neighbor_id, w)


class BackgroundScheduler:
    """Runs periodic training + cache recomputation as asyncio tasks."""

    def __init__(self, trainer: Trainer, cfg: "AppConfig"):
        self._trainer = trainer
        self._train_interval = cfg.trainer.train_interval_sec
        self._task: asyncio.Task | None = None

    def start(self) -> None:
        loop = asyncio.get_event_loop()
        self._task = loop.create_task(self._run())

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(self._train_interval)
            try:
                n = await asyncio.get_event_loop().run_in_executor(
                    None, self._trainer.train_once
                )
                if n:
                    logger.debug("Background trainer: %d signals processed", n)
            except Exception as e:
                logger.error("Background trainer error: %s", e)

    def stop(self) -> None:
        if self._task:
            self._task.cancel()
