from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field

import tiktoken

from .config import AppConfig


@dataclass
class RawChunk:
    content: str
    heading_level: int = 0   # 0 = no heading, 1/2/3 = h1/h2/h3
    heading_title: str = ""


@dataclass
class ChunkNode:
    node_id: str
    doc_id: str
    content: str
    token_count: int
    is_leaf: bool
    is_root: bool
    heading_level: int = 0
    parent_id: str | None = None
    child_order: int = 0
    children: list["ChunkNode"] = field(default_factory=list)


_HEADING_RE = re.compile(r"^(#{1,3})\s+(.+)$", re.MULTILINE)


def _count_tokens(text: str, enc: tiktoken.Encoding) -> int:
    return len(enc.encode(text))


def _split_on_headings(text: str) -> list[RawChunk]:
    """Split markdown text into sections by h1/h2/h3 headings."""
    matches = list(_HEADING_RE.finditer(text))
    if not matches:
        return [RawChunk(content=text.strip())]

    chunks: list[RawChunk] = []

    # Text before first heading
    preamble = text[: matches[0].start()].strip()
    if preamble:
        chunks.append(RawChunk(content=preamble))

    pending_headings: list[str] = []  # empty headings to prepend to next section
    for i, m in enumerate(matches):
        heading_level = len(m.group(1))
        heading_title = m.group(2).strip()
        start = m.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)
        section_text = text[start:end].strip()
        # Check if section is empty (heading line only, no body text)
        body = section_text.split("\n", 1)[1].strip() if "\n" in section_text else ""
        if not body:
            # Accumulate empty heading to merge with next non-empty section
            pending_headings.append(section_text)
            continue
        # Prepend any accumulated empty headings
        if pending_headings:
            section_text = "\n\n".join(pending_headings) + "\n\n" + section_text
            pending_headings.clear()
        chunks.append(
            RawChunk(
                content=section_text,
                heading_level=heading_level,
                heading_title=heading_title,
            )
        )

    # If trailing empty headings remain with no following section, append to last chunk
    if pending_headings and chunks:
        chunks[-1] = RawChunk(
            content=chunks[-1].content + "\n\n" + "\n\n".join(pending_headings),
            heading_level=chunks[-1].heading_level,
            heading_title=chunks[-1].heading_title,
        )

    return chunks


def _split_on_paragraphs(text: str, max_tokens: int, enc: tiktoken.Encoding) -> list[str]:
    """Split text into paragraph-based sub-chunks within token limit."""
    paragraphs = [p.strip() for p in re.split(r"\n\n+", text) if p.strip()]
    sub_chunks: list[str] = []
    current: list[str] = []
    current_tokens = 0

    for para in paragraphs:
        para_tokens = _count_tokens(para, enc)
        if current_tokens + para_tokens > max_tokens and current:
            sub_chunks.append("\n\n".join(current))
            current = []
            current_tokens = 0
        current.append(para)
        current_tokens += para_tokens

    if current:
        sub_chunks.append("\n\n".join(current))

    # If any single paragraph is still too big, split by sentences
    result: list[str] = []
    for chunk in sub_chunks:
        if _count_tokens(chunk, enc) <= max_tokens:
            result.append(chunk)
        else:
            sentences = re.split(r"(?<=[.!?])\s+", chunk)
            buf: list[str] = []
            buf_tokens = 0
            for s in sentences:
                st = _count_tokens(s, enc)
                if buf_tokens + st > max_tokens and buf:
                    result.append(" ".join(buf))
                    buf = []
                    buf_tokens = 0
                buf.append(s)
                buf_tokens += st
            if buf:
                result.append(" ".join(buf))

    return result or [text]


def _add_overlap(
    sub_chunks: list[str], overlap_tokens: int, enc: tiktoken.Encoding
) -> list[str]:
    """Prepend the last `overlap_tokens` tokens of chunk i to chunk i+1."""
    if len(sub_chunks) <= 1:
        return sub_chunks
    result = [sub_chunks[0]]
    for i in range(1, len(sub_chunks)):
        prev_tokens = enc.encode(sub_chunks[i - 1])
        overlap = enc.decode(prev_tokens[-overlap_tokens:]) if len(prev_tokens) > overlap_tokens else sub_chunks[i - 1]
        result.append(overlap + "\n\n" + sub_chunks[i])
    return result


class Chunker:
    def __init__(self, cfg: AppConfig):
        self._max_tokens = cfg.chunk.max_tokens
        self._overlap = cfg.chunk.overlap_tokens
        self._enc = tiktoken.get_encoding(cfg.chunk.tiktoken_model)

    def chunk_document(self, doc_id: str, text: str) -> list[ChunkNode]:
        """
        Returns a flat list of ChunkNodes (with parent_id set).
        The root node is the one with is_root=True.
        """
        total_tokens = _count_tokens(text, self._enc)

        if total_tokens <= self._max_tokens:
            # Single node: both leaf and root
            nid = str(uuid.uuid4())
            return [
                ChunkNode(
                    node_id=nid,
                    doc_id=doc_id,
                    content=text,
                    token_count=total_tokens,
                    is_leaf=True,
                    is_root=True,
                )
            ]

        # Multi-section document
        raw_sections = _split_on_headings(text)
        leaf_nodes: list[ChunkNode] = []

        for section in raw_sections:
            section_tokens = _count_tokens(section.content, self._enc)
            if section_tokens <= self._max_tokens:
                nid = str(uuid.uuid4())
                leaf_nodes.append(
                    ChunkNode(
                        node_id=nid,
                        doc_id=doc_id,
                        content=section.content,
                        token_count=section_tokens,
                        is_leaf=True,
                        is_root=False,
                        heading_level=section.heading_level,
                    )
                )
            else:
                # Sub-split large section on paragraphs
                sub_texts = _split_on_paragraphs(
                    section.content, self._max_tokens, self._enc
                )
                sub_texts = _add_overlap(sub_texts, self._overlap, self._enc)
                for sub_text in sub_texts:
                    nid = str(uuid.uuid4())
                    leaf_nodes.append(
                        ChunkNode(
                            node_id=nid,
                            doc_id=doc_id,
                            content=sub_text,
                            token_count=_count_tokens(sub_text, self._enc),
                            is_leaf=True,
                            is_root=False,
                            heading_level=section.heading_level,
                        )
                    )

        # Build hierarchy: create summary nodes until root fits in max_tokens
        all_nodes: list[ChunkNode] = list(leaf_nodes)
        current_level = leaf_nodes

        while len(current_level) > 1:
            summary_text = self._build_summary_text(current_level)
            summary_tokens = _count_tokens(summary_text, self._enc)

            if summary_tokens <= self._max_tokens:
                # This is the root
                root_nid = str(uuid.uuid4())
                root = ChunkNode(
                    node_id=root_nid,
                    doc_id=doc_id,
                    content=summary_text,
                    token_count=summary_tokens,
                    is_leaf=False,
                    is_root=True,
                    children=current_level,
                )
                for i, child in enumerate(current_level):
                    child.parent_id = root_nid
                    child.child_order = i
                all_nodes.append(root)
                break
            else:
                # Summary too long — chunk the summary nodes into groups
                group_size = max(2, self._max_tokens // 100)  # heuristic
                groups = [
                    current_level[i : i + group_size]
                    for i in range(0, len(current_level), group_size)
                ]
                new_level: list[ChunkNode] = []
                for group in groups:
                    group_summary = self._build_summary_text(group)
                    group_tokens = _count_tokens(group_summary, self._enc)
                    gnid = str(uuid.uuid4())
                    gnode = ChunkNode(
                        node_id=gnid,
                        doc_id=doc_id,
                        content=group_summary,
                        token_count=group_tokens,
                        is_leaf=False,
                        is_root=False,
                        children=group,
                    )
                    for i, child in enumerate(group):
                        child.parent_id = gnid
                        child.child_order = i
                    all_nodes.append(gnode)
                    new_level.append(gnode)
                current_level = new_level
        else:
            # Only one node left at this level — it becomes root
            if current_level:
                current_level[0].is_root = True

        return all_nodes

    def _build_summary_text(self, nodes: list[ChunkNode]) -> str:
        lines = ["## Table of Contents\n"]
        for i, node in enumerate(nodes):
            # Use heading title if available, otherwise first 50 chars of content
            if node.heading_level and node.content:
                # Extract heading line from content
                first_line = node.content.split("\n", 1)[0].lstrip("# ").strip()
                label = first_line[:80] if first_line else node.content[:50].strip()
            else:
                label = node.content[:50].replace("\n", " ").strip()
                if len(node.content) > 50:
                    label += "..."
            lines.append(f"{i + 1}. {label}")
        return "\n".join(lines)
