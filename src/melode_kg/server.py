from __future__ import annotations

import hashlib
import time
from typing import TYPE_CHECKING

from mcp.server.fastmcp import FastMCP

if TYPE_CHECKING:
    from .ingest import IngestPipeline
    from .retrieval import RetrievalEngine

mcp = FastMCP("melode-kg", host="0.0.0.0", port=18000)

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
    """Search the knowledge graph for chunks relevant to a topic.

    Returns a ranked list of summaries with scores normalized to [0, 1].
    Use view_node on interesting results to see full content.

    Args:
        prompt: Natural-language search query or topic.
        k: Maximum number of results (default 10).
        fresh: Boost recently added or accessed nodes.
        session_id: Session ID for navigation tracking (use a consistent ID per conversation).

    Returns:
        List of {node_id, description, score, type, token_count, source}.
        - type: "document", "section", or "chunk"
        - token_count: approximate tokens in full content (check before calling view_node)
        - source: originating file name, or "note" for user-added notes
    """
    if _retrieval is None:
        return [{"error": "Retrieval engine not initialized"}]
    ads = await _retrieval.query(prompt, k=k, fresh_boost=fresh, session_id=session_id)
    return [
        {
            "node_id": a.node_id,
            "description": a.description,
            "score": a.score,
            "type": a.type,
            "token_count": a.token_count,
            "source": a.source,
        }
        for a in ads
    ]


@mcp.tool()
async def view_node(
    node_id: str,
    session_id: str = "default",
    max_content_tokens: int | None = None,
) -> dict:
    """Retrieve full content of a knowledge chunk plus links to related chunks.

    Use node_id from query results. Returns the chunk's text, its position
    in the document hierarchy (breadcrumb), and lists of neighbors/children
    for further navigation.

    Args:
        node_id: UUID of the node (from query results).
        session_id: Session ID for navigation tracking.
        max_content_tokens: If set, truncate content to this many tokens (approximate). Useful for large documents.

    Returns:
        {node_id, type, content, description, token_count, source, breadcrumb,
         parent_id, child_count, sibling_count, neighbors, children}.
        - breadcrumb: section hierarchy path like "Document > Section > Subsection"
        - neighbors: related chunks [{node_id, description, score, type}]
        - children: sub-chunks [{node_id, description, type}]
    """
    if _retrieval is None:
        return {"error": "Retrieval engine not initialized"}
    return await _retrieval.get_node_detail(
        node_id, session_id=session_id, max_content_tokens=max_content_tokens
    )


@mcp.tool()
async def add_document(doc_id: str, text: str) -> dict:
    """Ingest a document into the knowledge graph, splitting it into chunks.

    The document is chunked by headings and size, embedded, and indexed.
    Use query to search the ingested content afterward.

    Args:
        doc_id: Unique identifier for this document (e.g. file path or slug).
        text: Full text content to ingest (Markdown supported).

    Returns:
        {doc_id, node_count} — number of chunks created.
    """
    if _pipeline is None:
        return {"error": "Ingestion pipeline not initialized"}
    node_ids = await _pipeline.ingest_text(text, doc_id=doc_id, file_path="", file_mtime=time.time())
    return {"doc_id": doc_id, "node_count": len(node_ids)}


@mcp.tool()
async def add_note(text: str, title: str = "") -> dict:
    """Quick-add a short note or conversation snippet into the knowledge graph.

    Creates a document with an auto-generated ID. Good for saving insights,
    conversation excerpts, or scratch notes that should be searchable later.

    Args:
        text: Note content to store.
        title: Optional short title (used as doc_id prefix for identification).

    Returns:
        {doc_id, node_count} — the generated doc_id and number of chunks created.
    """
    if _pipeline is None:
        return {"error": "Ingestion pipeline not initialized"}
    safe_title = title.replace(" ", "_")[:32] if title else "note"
    doc_id = f"{safe_title}_{hashlib.sha1((text + str(time.time())).encode()).hexdigest()[:8]}"
    node_ids = await _pipeline.ingest_text(text, doc_id=doc_id, file_path="", file_mtime=time.time())
    return {"doc_id": doc_id, "node_count": len(node_ids)}


@mcp.tool()
async def get_file_path(node_id: str) -> dict:
    """Get the source file path for a node, for use with file-based tools.

    Useful for opening the original document in Obsidian or another editor.

    Args:
        node_id: UUID of the node (from query or view_node results).

    Returns:
        {node_id, file_path} — file_path is null if the node is from a note, not a file.
    """
    if _retrieval is None:
        return {"error": "Retrieval engine not initialized"}
    path = await _retrieval.get_file_path(node_id)
    return {"node_id": node_id, "file_path": path}
