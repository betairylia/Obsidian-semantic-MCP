from __future__ import annotations

import hashlib
import time
import uuid
from typing import TYPE_CHECKING

from mcp.server.fastmcp import FastMCP

if TYPE_CHECKING:
    from .ingest import IngestPipeline
    from .retrieval import RetrievalEngine

mcp = FastMCP("melode-kg", description="Self-learning knowledge graph for agent memory")

# These are set at startup by main.py
_pipeline: "IngestPipeline | None" = None
_retrieval: "RetrievalEngine | None" = None


def setup(pipeline: "IngestPipeline", retrieval: "RetrievalEngine") -> None:
    global _pipeline, _retrieval
    _pipeline = pipeline
    _retrieval = retrieval


@mcp.tool()
async def query(
    prompt: str,
    k: int = 10,
    fresh: bool = False,
    session_id: str = "default",
) -> list[dict]:
    """
    Search the knowledge graph and return a list of relevant node advertisements.

    Args:
        prompt: The search query or topic to find related content for.
        k: Maximum number of results to return (default 10).
        fresh: If True, boost recently added/accessed nodes.
        session_id: Session identifier for tracking navigation chains.

    Returns:
        List of advertisements with node_id, description, and relevance score.
    """
    if _retrieval is None:
        return [{"error": "Retrieval engine not initialized"}]
    ads = await _retrieval.query(prompt, k=k, fresh_boost=fresh, session_id=session_id)
    return [
        {
            "node_id": a.node_id,
            "description": a.description,
            "score": round(a.score, 4),
            "is_leaf": a.is_leaf,
            "is_root": a.is_root,
        }
        for a in ads
    ]


@mcp.tool()
async def view_node(node_id: str, session_id: str = "default") -> dict:
    """
    View full content of a node plus its neighbors and children advertisements.

    Args:
        node_id: The UUID of the node to view.
        session_id: Session identifier for training signal collection.

    Returns:
        Dict with content, description, neighbors list, and children list.
    """
    if _retrieval is None:
        return {"error": "Retrieval engine not initialized"}
    return await _retrieval.get_node_detail(node_id, session_id=session_id)


@mcp.tool()
async def add_document(doc_id: str, text: str) -> dict:
    """
    Ingest a document into the knowledge graph.

    Args:
        doc_id: Unique identifier for this document (e.g. filename or UUID).
        text: The full text content to ingest.

    Returns:
        Dict with doc_id and list of created node_ids.
    """
    if _pipeline is None:
        return {"error": "Ingestion pipeline not initialized"}
    node_ids = await _pipeline.ingest_text(text, doc_id=doc_id, file_path="", file_mtime=time.time())
    return {"doc_id": doc_id, "node_count": len(node_ids), "node_ids": node_ids}


@mcp.tool()
async def add_note(text: str, title: str = "") -> dict:
    """
    Quick-add a note or conversation snippet into the knowledge graph.

    Args:
        text: The note content to store.
        title: Optional title for the note (used as doc_id prefix).

    Returns:
        Dict with generated doc_id and list of created node_ids.
    """
    if _pipeline is None:
        return {"error": "Ingestion pipeline not initialized"}
    safe_title = title.replace(" ", "_")[:32] if title else "note"
    doc_id = f"{safe_title}_{hashlib.sha1((text + str(time.time())).encode()).hexdigest()[:8]}"
    node_ids = await _pipeline.ingest_text(text, doc_id=doc_id, file_path="", file_mtime=time.time())
    return {"doc_id": doc_id, "node_count": len(node_ids), "node_ids": node_ids}


@mcp.tool()
async def get_file_path(node_id: str) -> dict:
    """
    Get the source file path for a node (for use with other tools like obsidian MCP).

    Args:
        node_id: The UUID of the node.

    Returns:
        Dict with node_id and file_path (or null if not from a file).
    """
    if _retrieval is None:
        return {"error": "Retrieval engine not initialized"}
    path = await _retrieval.get_file_path(node_id)
    return {"node_id": node_id, "file_path": path}
