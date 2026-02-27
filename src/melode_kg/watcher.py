from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING

from watchdog.events import FileSystemEvent, FileSystemEventHandler
from watchdog.observers import Observer

if TYPE_CHECKING:
    from .config import AppConfig
    from .ingest import IngestPipeline

logger = logging.getLogger(__name__)


class _DebounceTimer:
    """Per-path debounce: fires callback only after quiet period."""

    def __init__(self, delay: float, callback):
        self._delay = delay
        self._callback = callback
        self._timers: dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    def trigger(self, path: str, action: str) -> None:
        with self._lock:
            existing = self._timers.pop(path, None)
            if existing:
                existing.cancel()
            t = threading.Timer(self._delay, self._fire, args=(path, action))
            self._timers[path] = t
            t.start()

    def _fire(self, path: str, action: str) -> None:
        with self._lock:
            self._timers.pop(path, None)
        self._callback(path, action)

    def cancel_all(self) -> None:
        with self._lock:
            for t in self._timers.values():
                t.cancel()
            self._timers.clear()


class _VaultEventHandler(FileSystemEventHandler):
    def __init__(self, debounce: _DebounceTimer, extensions: list[str]):
        self._debounce = debounce
        self._extensions = set(extensions)

    def _relevant(self, path: str) -> bool:
        return Path(path).suffix in self._extensions

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._relevant(event.src_path):
            self._debounce.trigger(event.src_path, "upsert")

    def on_modified(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._relevant(event.src_path):
            self._debounce.trigger(event.src_path, "upsert")

    def on_deleted(self, event: FileSystemEvent) -> None:
        if not event.is_directory and self._relevant(event.src_path):
            self._debounce.trigger(event.src_path, "delete")

    def on_moved(self, event: FileSystemEvent) -> None:
        if not event.is_directory:
            if self._relevant(event.src_path):
                self._debounce.trigger(event.src_path, "delete")
            if self._relevant(event.dest_path):
                self._debounce.trigger(event.dest_path, "upsert")


class VaultWatcher:
    """
    Watches vault directory for .md changes and triggers re-ingestion.
    On startup, performs a full scan to sync DB with filesystem.
    """

    def __init__(self, cfg: "AppConfig", pipeline: "IngestPipeline"):
        self._cfg = cfg
        self._pipeline = pipeline
        self._vault = Path(cfg.vault_path)
        self._extensions = cfg.watcher.extensions
        self._loop: asyncio.AbstractEventLoop | None = None
        self._debounce = _DebounceTimer(
            cfg.watcher.debounce_sec, self._handle_event
        )
        self._observer: Observer | None = None

    def _handle_event(self, path: str, action: str) -> None:
        """Called from debounce thread; schedules coroutine on event loop."""
        if self._loop is None:
            return
        coro = self._process(path, action)
        asyncio.run_coroutine_threadsafe(coro, self._loop)

    async def _process(self, path: str, action: str) -> None:
        try:
            if action == "upsert":
                logger.info("Watcher: ingesting %s", path)
                await self._pipeline.ingest_file(path)
            elif action == "delete":
                logger.info("Watcher: deleting %s", path)
                await self._pipeline.delete_file(path)
        except Exception as e:
            logger.error("Watcher error processing %s (%s): %s", path, action, e)

    async def startup_scan(self) -> None:
        """Full scan: ingest new/modified files, remove deleted ones."""
        logger.info("Vault startup scan: %s", self._vault)

        # Collect all current .md files
        fs_files: dict[str, float] = {}
        for ext in self._extensions:
            for fp in self._vault.rglob(f"*{ext}"):
                try:
                    fs_files[str(fp)] = fp.stat().st_mtime
                except OSError:
                    pass

        # Ingest new or modified files
        for path, mtime in fs_files.items():
            if self._pipeline.file_needs_reingestion(path):
                logger.info("Startup scan: ingesting %s", path)
                try:
                    await self._pipeline.ingest_file(path)
                except Exception as e:
                    logger.error("Startup ingest failed for %s: %s", path, e)

        # Remove nodes for files that no longer exist
        db_docs = self._pipeline._db.list_documents()
        for doc in db_docs:
            fp = doc["file_path"]
            if fp and fp not in fs_files and Path(fp).exists() is False:
                logger.info("Startup scan: removing deleted file %s", fp)
                try:
                    await self._pipeline.delete_file(fp)
                except Exception as e:
                    logger.error("Startup delete failed for %s: %s", fp, e)

        logger.info("Startup scan complete: %d files in vault", len(fs_files))

    def start(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop
        handler = _VaultEventHandler(self._debounce, self._extensions)
        self._observer = Observer()
        self._observer.schedule(handler, str(self._vault), recursive=True)
        self._observer.start()
        logger.info("Vault watcher started on %s", self._vault)

    def stop(self) -> None:
        self._debounce.cancel_all()
        if self._observer:
            self._observer.stop()
            self._observer.join()
        logger.info("Vault watcher stopped")
