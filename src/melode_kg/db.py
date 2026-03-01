from __future__ import annotations

import sqlite3
import time
from pathlib import Path
from typing import Any


SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id       TEXT PRIMARY KEY,
    file_path    TEXT NOT NULL,
    file_mtime   REAL NOT NULL,
    content_hash TEXT NOT NULL DEFAULT '',
    ingested_at  REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
    node_id       TEXT PRIMARY KEY,
    doc_id        TEXT NOT NULL REFERENCES documents(doc_id) ON DELETE CASCADE,
    content       TEXT NOT NULL,
    description   TEXT,
    token_count   INTEGER NOT NULL DEFAULT 0,
    created_at    REAL NOT NULL,
    last_accessed REAL NOT NULL,
    is_leaf       INTEGER NOT NULL DEFAULT 0,
    is_root       INTEGER NOT NULL DEFAULT 0,
    parent_id     TEXT REFERENCES nodes(node_id),
    child_order   INTEGER,
    heading_level INTEGER
);

CREATE TABLE IF NOT EXISTS edges (
    source_id  TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    target_id  TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    weight     REAL NOT NULL DEFAULT 0.0,
    last_updated REAL NOT NULL,
    PRIMARY KEY (source_id, target_id)
);

CREATE TABLE IF NOT EXISTS access_log (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id  TEXT NOT NULL,
    node_id     TEXT NOT NULL,
    accessed_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS raw_references (
    node_id     TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    ref_name    TEXT NOT NULL,
    ref_heading TEXT NOT NULL DEFAULT '',
    PRIMARY KEY (node_id, ref_name, ref_heading)
);

CREATE TABLE IF NOT EXISTS node_links (
    source_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    target_id TEXT NOT NULL REFERENCES nodes(node_id) ON DELETE CASCADE,
    PRIMARY KEY (source_id, target_id)
);

CREATE INDEX IF NOT EXISTS idx_nodes_doc ON nodes(doc_id);
CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id);
CREATE INDEX IF NOT EXISTS idx_access_log_session ON access_log(session_id, accessed_at);
CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source_id);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target_id);
CREATE INDEX IF NOT EXISTS idx_raw_references_ref ON raw_references(ref_name);
CREATE INDEX IF NOT EXISTS idx_node_links_source ON node_links(source_id);
CREATE INDEX IF NOT EXISTS idx_node_links_target ON node_links(target_id);
"""


class Database:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn: sqlite3.Connection | None = None

    def connect(self) -> None:
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA foreign_keys=ON")
        self._conn.executescript(SCHEMA)
        # Migration: add content_hash column if missing (existing DBs)
        cols = {r[1] for r in self._conn.execute("PRAGMA table_info(documents)").fetchall()}
        if "content_hash" not in cols:
            self._conn.execute("ALTER TABLE documents ADD COLUMN content_hash TEXT NOT NULL DEFAULT ''")
        # Migration: drop action_type column from access_log (existing DBs)
        al_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(access_log)").fetchall()}
        if "action_type" in al_cols:
            self._conn.executescript("""
                CREATE TABLE IF NOT EXISTS access_log_new (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id  TEXT NOT NULL,
                    node_id     TEXT NOT NULL,
                    accessed_at REAL NOT NULL
                );
                INSERT INTO access_log_new (id, session_id, node_id, accessed_at)
                    SELECT id, session_id, node_id, accessed_at FROM access_log;
                DROP TABLE access_log;
                ALTER TABLE access_log_new RENAME TO access_log;
                CREATE INDEX IF NOT EXISTS idx_access_log_session ON access_log(session_id, accessed_at);
            """)
        # Migration: detect legacy embedding column (FAISS → Milvus migration)
        node_cols = {r[1] for r in self._conn.execute("PRAGMA table_info(nodes)").fetchall()}
        self._has_legacy_embeddings = "embedding" in node_cols
        self._conn.commit()

    @property
    def conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Database not connected; call connect() first")
        return self._conn

    def close(self) -> None:
        if self._conn:
            self._conn.close()
            self._conn = None

    # ── Documents ────────────────────────────────────────────────────────────

    def upsert_document(self, doc_id: str, file_path: str, file_mtime: float, content_hash: str = "") -> None:
        self.conn.execute(
            """
            INSERT INTO documents (doc_id, file_path, file_mtime, content_hash, ingested_at)
            VALUES (?, ?, ?, ?, ?)
            ON CONFLICT(doc_id) DO UPDATE SET
                file_path    = excluded.file_path,
                file_mtime   = excluded.file_mtime,
                content_hash = excluded.content_hash,
                ingested_at  = excluded.ingested_at
            """,
            (doc_id, file_path, file_mtime, content_hash, time.time()),
        )
        self.conn.commit()

    def get_document(self, doc_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE doc_id = ?", (doc_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_document_by_path(self, file_path: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM documents WHERE file_path = ?", (file_path,)
        ).fetchone()
        return dict(row) if row else None

    def list_documents(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM documents").fetchall()
        return [dict(r) for r in rows]

    def delete_document(self, doc_id: str) -> None:
        self.conn.execute("DELETE FROM documents WHERE doc_id = ?", (doc_id,))
        self.conn.commit()

    # ── Nodes ────────────────────────────────────────────────────────────────

    def insert_node(
        self,
        node_id: str,
        doc_id: str,
        content: str,
        token_count: int,
        is_leaf: bool,
        is_root: bool,
        description: str = "",
        parent_id: str | None = None,
        child_order: int | None = None,
        heading_level: int | None = None,
    ) -> None:
        now = time.time()
        self.conn.execute(
            """
            INSERT OR REPLACE INTO nodes
                (node_id, doc_id, content, description, token_count,
                 created_at, last_accessed, is_leaf, is_root,
                 parent_id, child_order, heading_level)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                node_id, doc_id, content, description, token_count,
                now, now, int(is_leaf), int(is_root),
                parent_id, child_order, heading_level,
            ),
        )

    def get_node(self, node_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM nodes WHERE node_id = ?", (node_id,)
        ).fetchone()
        if row:
            return dict(row)
        # Support prefix lookup (e.g., first 8 chars of UUID)
        if len(node_id) < 36:
            row = self.conn.execute(
                "SELECT * FROM nodes WHERE node_id LIKE ? LIMIT 1",
                (node_id + "%",),
            ).fetchone()
            return dict(row) if row else None
        return None

    def get_nodes_batch(self, node_ids: list[str]) -> dict[str, dict[str, Any]]:
        """Fetch multiple nodes in one query. Returns {node_id: row_dict}."""
        if not node_ids:
            return {}
        placeholders = ",".join("?" * len(node_ids))
        rows = self.conn.execute(
            f"SELECT * FROM nodes WHERE node_id IN ({placeholders})",
            node_ids,
        ).fetchall()
        return {r["node_id"]: dict(r) for r in rows}

    def get_nodes_by_doc(self, doc_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE doc_id = ?", (doc_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_children(self, parent_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE parent_id = ? ORDER BY child_order",
            (parent_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def update_node_description(self, node_id: str, description: str) -> None:
        self.conn.execute(
            "UPDATE nodes SET description = ? WHERE node_id = ?",
            (description, node_id),
        )

    def touch_node(self, node_id: str) -> None:
        self.conn.execute(
            "UPDATE nodes SET last_accessed = ? WHERE node_id = ?",
            (time.time(), node_id),
        )

    def delete_nodes_by_doc(self, doc_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT node_id FROM nodes WHERE doc_id = ?", (doc_id,)
        ).fetchall()
        ids = [r[0] for r in rows]
        self.conn.execute("DELETE FROM nodes WHERE doc_id = ?", (doc_id,))
        return ids

    def get_breadcrumb(self, node_id: str) -> str:
        """Walk parent_id chain to build a breadcrumb like 'Document > Section > Subsection'."""
        parts: list[str] = []
        current_id: str | None = node_id
        seen: set[str] = set()
        while current_id and current_id not in seen:
            seen.add(current_id)
            node = self.get_node(current_id)
            if not node:
                break
            desc = node.get("description") or node["content"]
            label = desc.strip().split("\n")[0][:30]
            parts.append(label)
            current_id = node.get("parent_id")
        parts.reverse()
        return " > ".join(parts)

    def get_child_count(self, parent_id: str) -> int:
        row = self.conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE parent_id = ?", (parent_id,)
        ).fetchone()
        return row[0] if row else 0

    def get_sibling_count(self, node_id: str) -> int:
        node = self.get_node(node_id)
        if not node or not node.get("parent_id"):
            return 0
        row = self.conn.execute(
            "SELECT COUNT(*) FROM nodes WHERE parent_id = ?", (node["parent_id"],)
        ).fetchone()
        return (row[0] - 1) if row else 0

    def get_all_node_ids(self) -> list[str]:
        rows = self.conn.execute("SELECT node_id FROM nodes").fetchall()
        return [r[0] for r in rows]

    # ── Legacy migration helpers (FAISS → Milvus) ─────────────────────────

    def get_legacy_embeddings(self) -> list[dict[str, Any]]:
        """Read old BLOB embeddings for one-time migration to Milvus."""
        if not self._has_legacy_embeddings:
            return []
        rows = self.conn.execute(
            "SELECT node_id, embedding FROM nodes WHERE embedding IS NOT NULL"
        ).fetchall()
        return [dict(r) for r in rows]

    def drop_embedding_column(self) -> None:
        """Drop the legacy embedding BLOB column after migration."""
        if not self._has_legacy_embeddings:
            return
        self.conn.execute("ALTER TABLE nodes DROP COLUMN embedding")
        self.conn.commit()
        self._has_legacy_embeddings = False

    # ── Edges ────────────────────────────────────────────────────────────────

    def upsert_edge(self, source_id: str, target_id: str, weight: float) -> None:
        now = time.time()
        self.conn.execute(
            """
            INSERT INTO edges (source_id, target_id, weight, last_updated)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(source_id, target_id) DO UPDATE SET
                weight = excluded.weight,
                last_updated = excluded.last_updated
            """,
            (source_id, target_id, weight, now),
        )

    def get_edges_for_node(self, node_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            """
            SELECT source_id, target_id, weight FROM edges
            WHERE source_id = ? OR target_id = ?
            """,
            (node_id, node_id),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_edges(self) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT source_id, target_id, weight FROM edges"
        ).fetchall()
        return [dict(r) for r in rows]

    def delete_edges_for_nodes(self, node_ids: list[str]) -> None:
        if not node_ids:
            return
        placeholders = ",".join("?" * len(node_ids))
        self.conn.execute(
            f"DELETE FROM edges WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})",
            node_ids + node_ids,
        )

    # ── Access Log ───────────────────────────────────────────────────────────

    def log_access(
        self,
        session_id: str,
        node_id: str,
    ) -> None:
        self.conn.execute(
            """
            INSERT INTO access_log (session_id, node_id, accessed_at)
            VALUES (?, ?, ?)
            """,
            (session_id, node_id, time.time()),
        )
        self.conn.commit()

    def get_accesses_after(self, after_id: int) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM access_log WHERE id > ? ORDER BY accessed_at",
            (after_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_max_access_id(self) -> int:
        row = self.conn.execute("SELECT MAX(id) FROM access_log").fetchone()
        return row[0] or 0

    # ── Raw References ──────────────────────────────────────────────────────

    def insert_raw_reference(self, node_id: str, ref_name: str, ref_heading: str = "") -> None:
        self.conn.execute(
            "INSERT OR IGNORE INTO raw_references (node_id, ref_name, ref_heading) VALUES (?, ?, ?)",
            (node_id, ref_name, ref_heading),
        )

    def get_raw_references_by_node(self, node_id: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM raw_references WHERE node_id = ?", (node_id,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_raw_references_by_target(self, ref_name: str) -> list[dict[str, Any]]:
        rows = self.conn.execute(
            "SELECT * FROM raw_references WHERE ref_name = ?", (ref_name,)
        ).fetchall()
        return [dict(r) for r in rows]

    def get_all_raw_references(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT * FROM raw_references").fetchall()
        return [dict(r) for r in rows]

    def delete_raw_references_by_nodes(self, node_ids: list[str]) -> None:
        if not node_ids:
            return
        placeholders = ",".join("?" * len(node_ids))
        self.conn.execute(
            f"DELETE FROM raw_references WHERE node_id IN ({placeholders})",
            node_ids,
        )

    # ── Node Links ───────────────────────────────────────────────────────────

    def insert_node_link(self, source_id: str, target_id: str) -> None:
        # Store directed: source = node containing [[ref]], target = referenced node
        self.conn.execute(
            "INSERT OR IGNORE INTO node_links (source_id, target_id) VALUES (?, ?)",
            (source_id, target_id),
        )

    def get_all_node_links(self) -> list[dict[str, Any]]:
        rows = self.conn.execute("SELECT source_id, target_id FROM node_links").fetchall()
        return [dict(r) for r in rows]

    def get_node_links_for_node(self, node_id: str) -> list[str]:
        rows = self.conn.execute(
            "SELECT source_id, target_id FROM node_links WHERE source_id = ? OR target_id = ?",
            (node_id, node_id),
        ).fetchall()
        result = []
        for r in rows:
            other = r["target_id"] if r["source_id"] == node_id else r["source_id"]
            result.append(other)
        return result

    def delete_node_links_for_nodes(self, node_ids: list[str]) -> None:
        """Delete all links where any of node_ids is involved (either side)."""
        if not node_ids:
            return
        placeholders = ",".join("?" * len(node_ids))
        self.conn.execute(
            f"DELETE FROM node_links WHERE source_id IN ({placeholders}) OR target_id IN ({placeholders})",
            node_ids + node_ids,
        )

    def delete_outgoing_node_links(self, node_ids: list[str]) -> None:
        """Delete only links where source_id (the referencing node) is in node_ids.

        Preserves links from OTHER docs pointing TO these nodes.
        """
        if not node_ids:
            return
        placeholders = ",".join("?" * len(node_ids))
        self.conn.execute(
            f"DELETE FROM node_links WHERE source_id IN ({placeholders})",
            node_ids,
        )

    # ── Document / Node helpers for reference resolution ─────────────────────

    def find_doc_by_filename(self, filename: str) -> dict[str, Any] | None:
        """Find a document whose file_path ends with the given filename."""
        row = self.conn.execute(
            "SELECT * FROM documents WHERE file_path LIKE ?",
            (f"%/{filename}",),
        ).fetchone()
        if row:
            return dict(row)
        # Also try exact match (for root-level files)
        row = self.conn.execute(
            "SELECT * FROM documents WHERE file_path = ?",
            (filename,),
        ).fetchone()
        return dict(row) if row else None

    def get_root_node_for_doc(self, doc_id: str) -> dict[str, Any] | None:
        row = self.conn.execute(
            "SELECT * FROM nodes WHERE doc_id = ? AND is_root = 1 LIMIT 1",
            (doc_id,),
        ).fetchone()
        return dict(row) if row else None

    def find_node_by_heading_in_doc(self, doc_id: str, heading: str) -> dict[str, Any] | None:
        """Find a node in a document whose description best matches a heading."""
        heading_lower = heading.lower().strip()
        rows = self.conn.execute(
            "SELECT * FROM nodes WHERE doc_id = ? AND description IS NOT NULL",
            (doc_id,),
        ).fetchall()
        for r in rows:
            desc = (r["description"] or "").lower().strip()
            if heading_lower in desc or desc in heading_lower:
                return dict(r)
        return None

    def commit(self) -> None:
        self.conn.commit()
