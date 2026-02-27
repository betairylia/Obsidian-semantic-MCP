from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from pathlib import Path

# Prevent OpenMP crash when torch and faiss-cpu are both loaded (macOS)
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

from .config import load_config
from .db import Database
from .edge_cache import EdgeCache
from .embedding import EmbeddingClient, VectorIndex
from .ingest import IngestPipeline
from .retrieval import RetrievalEngine
from .server import mcp, setup as server_setup
from .trainer import BackgroundScheduler, Trainer
from .watcher import VaultWatcher
from .weight_model import WeightModel

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


async def _async_main(cfg_path: str = "config.yaml") -> None:
    cfg = load_config(cfg_path)

    # Ensure data directory exists
    Path(cfg.data_dir).mkdir(parents=True, exist_ok=True)

    # ── 1. DB ────────────────────────────────────────────────────────────────
    db = Database(cfg.db_path)
    db.connect()
    logger.info("Database connected: %s", cfg.db_path)

    # ── 2. Embedding client ───────────────────────────────────────────────────
    embed_client = EmbeddingClient(cfg)

    # ── 3. Vector index ───────────────────────────────────────────────────────
    index = VectorIndex(dim=cfg.embedding.embed_dim, path=str(cfg.faiss_path))
    index.load_or_create()
    if index.size == 0:
        # Rebuild from DB if index is empty but DB has embeddings
        rows = db.get_nodes_with_embeddings()
        if rows:
            logger.info("Rebuilding FAISS index from %d DB nodes", len(rows))
            index.rebuild_from_db_rows(rows)

    # ── 4. Weight model ───────────────────────────────────────────────────────
    weight_model = WeightModel(cfg)
    weight_model.load_checkpoint()
    logger.info("Weight model ready (step=%d)", weight_model._step)

    # ── 5. Edge cache ─────────────────────────────────────────────────────────
    edge_cache = EdgeCache(db, flush_interval=cfg.edge_cache.flush_interval_sec)
    edge_cache.load_from_db()
    edge_cache.start()

    # ── 6. Ingestion pipeline ──────────────────────────────────────────────────
    pipeline = IngestPipeline(cfg, db, index, embed_client, edge_cache)

    # ── 7. Vault watcher ──────────────────────────────────────────────────────
    watcher = VaultWatcher(cfg, pipeline)
    loop = asyncio.get_running_loop()

    # Startup scan before starting live watcher
    await watcher.startup_scan()
    index.save_if_dirty()  # Persist FAISS index after bulk startup ingestion
    watcher.start(loop)

    # ── 8. Retrieval engine ───────────────────────────────────────────────────
    retrieval = RetrievalEngine(cfg, db, index, embed_client, edge_cache)

    # ── 9. Trainer + scheduler ────────────────────────────────────────────────
    trainer = Trainer(cfg, db, edge_cache, weight_model)
    scheduler = BackgroundScheduler(trainer, cfg)
    scheduler.start()

    # ── 10. MCP server ────────────────────────────────────────────────────────
    server_setup(pipeline, retrieval)
    logger.info("MCP server ready")

    # ── Graceful shutdown ─────────────────────────────────────────────────────
    shutdown_event = asyncio.Event()

    def _signal_handler(*_):
        logger.info("Shutdown signal received")
        shutdown_event.set()

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, _signal_handler)

    # Run MCP server until shutdown signal
    server_task = asyncio.create_task(mcp.run_streamable_http_async())

    # Wait for either the server to finish or a shutdown signal
    shutdown_waiter = asyncio.create_task(shutdown_event.wait())
    done, pending = await asyncio.wait(
        [server_task, shutdown_waiter],
        return_when=asyncio.FIRST_COMPLETED,
    )

    # Cancel remaining tasks
    for task in pending:
        task.cancel()
        try:
            await task
        except asyncio.CancelledError:
            pass

    # Clean up resources
    scheduler.stop()
    watcher.stop()
    edge_cache.stop()
    weight_model.save_checkpoint()
    index.save()
    db.close()
    logger.info("Shutdown complete")

def main() -> None:
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    asyncio.run(_async_main(cfg_path))


if __name__ == "__main__":
    main()
