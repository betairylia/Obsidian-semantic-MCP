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
) -> str:
    """Search the knowledge graph for chunks relevant to a topic.

    Returns a ranked list of results. Use view_node on interesting node_ids
    to see full content.

    Args:
        prompt: Natural-language search query or topic.
        k: Maximum number of results (default 10).
        fresh: Boost recently added or accessed nodes.
        session_id: Session ID for navigation tracking (use a consistent ID per conversation).

    Returns:
        Plain text lines: node_id: description | type, score, tokens, source
    """
    if _retrieval is None:
        return "Error: Retrieval engine not initialized"
    ads = await _retrieval.query(prompt, k=k, fresh_boost=fresh, session_id=session_id)
    if not ads:
        return "No results found."
    lines = ["Results [node_id: description | type, score, tokens, source]:"]
    for a in ads:
        lines.append(f"{a.node_id[:8]}: {a.description} | {a.type}, {a.score}, {a.token_count}t, {a.source}")
    return "\n".join(lines)


@mcp.tool()
async def view_node(
    node_id: str,
    session_id: str = "default",
    max_content_tokens: int | None = None,
) -> str:
    """Retrieve full content of a knowledge chunk plus links to related chunks.

    Use node_id from query results. Returns the chunk's text, its position
    in the document hierarchy (breadcrumb), and lists of neighbors/children
    for further navigation.

    Args:
        node_id: UUID of the node (from query results, first 8 chars is enough).
        session_id: Session ID for navigation tracking.
        max_content_tokens: If set, truncate content to this many tokens (approximate).

    Returns:
        Plain text with node content, metadata, and navigation links.
    """
    if _retrieval is None:
        return "Error: Retrieval engine not initialized"
    d = await _retrieval.get_node_detail(
        node_id, session_id=session_id, max_content_tokens=max_content_tokens
    )
    if "error" in d:
        return f"Error: {d['error']}"
    lines = [
        f"[{d['type']}] {d['breadcrumb']}",
        f"Source: {d['source']} | {d['token_count']}t | {d.get('child_count', 0)} children, {d.get('sibling_count', 0)} siblings",
        "",
        d["content"],
    ]
    if d.get("related"):
        lines.append("")
        lines.append("Related [node_id: description | type, score, tokens, source]:")
        for r in d["related"]:
            lines.append(f"  {r['node_id'][:8]}: {r['description']} | {r['type']}, {r['score']}, {r.get('token_count', 0)}t, {r.get('source', '')}")
    if d.get("children"):
        lines.append("")
        lines.append("Children [node_id: description | type]:")
        for c in d["children"]:
            lines.append(f"  {c['node_id'][:8]}: {c['description']} | {c['type']}")
    return "\n".join(lines)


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
async def get_file_path(node_id: str) -> str:
    """Get the source file path for a node, for use with file-based tools.

    Useful for opening the original document in Obsidian or another editor.

    Args:
        node_id: UUID of the node (from query or view_node results, first 8 chars is enough).

    Returns:
        The file path, or a message if not found / from a note.
    """
    if _retrieval is None:
        return "Error: Retrieval engine not initialized"
    path = await _retrieval.get_file_path(node_id)
    if path:
        return path
    return "No file path (note or not found)"
