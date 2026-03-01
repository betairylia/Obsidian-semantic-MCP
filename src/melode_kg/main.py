from __future__ import annotations

import asyncio
import logging
import signal
import sys
from pathlib import Path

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
    index = VectorIndex(dim=cfg.embedding.embed_dim, path=str(cfg.milvus_path))
    index.load_or_create()
    # One-time migration: FAISS → Milvus
    if index.size == 0 and db._has_legacy_embeddings:
        from .embedding import _blob_to_ndarray
        rows = db.get_legacy_embeddings()
        if rows:
            logger.info("Migrating %d embeddings from SQLite to Milvus", len(rows))
            items = [
                (r["node_id"], _blob_to_ndarray(r["embedding"]))
                for r in rows if r["embedding"]
            ]
            if items:
                index.add_batch(items)
            db.drop_embedding_column()
            # Clean up old FAISS files
            for suffix in ("faiss.index", "faiss.index.meta.json"):
                old_file = Path(cfg.data_dir) / suffix
                if old_file.exists():
                    old_file.unlink()
                    logger.info("Removed old %s", old_file)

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

    # Resolve all [[references]] across documents after initial scan
    pipeline.resolve_all_references()
    edge_cache.load_links_from_db()
    logger.info("Obsidian reference links loaded")

    watcher.start(loop)

    # ── 8. Retrieval engine ───────────────────────────────────────────────────
    retrieval = RetrievalEngine(cfg, db, index, embed_client, edge_cache)

    # ── 9. Trainer + scheduler ────────────────────────────────────────────────
    trainer = Trainer(cfg, db, edge_cache, weight_model, index)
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
    index.close()
    db.close()
    logger.info("Shutdown complete")

def main() -> None:
    cfg_path = sys.argv[1] if len(sys.argv) > 1 else "config.yaml"
    asyncio.run(_async_main(cfg_path))


if __name__ == "__main__":
    main()
