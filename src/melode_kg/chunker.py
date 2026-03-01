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
    display_content: str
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
        self._summary_lines_per_node = cfg.chunk.summary_lines_per_node
        self._enc = tiktoken.get_encoding(cfg.chunk.tiktoken_model)

    def chunk_document(self, doc_id: str, text: str, is_leaf: bool = True) -> list[ChunkNode]:
        """
        Returns a flat list of ChunkNodes.
        Hierarchy building is handled by the ingest pipeline.
        """
        total_tokens = _count_tokens(text, self._enc)

        if total_tokens <= self._max_tokens:
            nid = str(uuid.uuid4())
            return [
                ChunkNode(
                    node_id=nid,
                    doc_id=doc_id,
                    content=text,
                    display_content=text,
                    token_count=total_tokens,
                    is_leaf=is_leaf,
                    is_root=False,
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
                        display_content=section.content,
                        token_count=section_tokens,
                        is_leaf=is_leaf,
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
                            display_content=sub_text,
                            token_count=_count_tokens(sub_text, self._enc),
                            is_leaf=is_leaf,
                            is_root=False,
                            heading_level=section.heading_level,
                        )
                    )

        return leaf_nodes
    
    def chunk_summaries(self, doc_id: str, display_text: str, text: str, children: list[ChunkNode]) -> list[ChunkNode]:

        lines = text.split('\n')
        display_lines = display_text.split('\n')

        if len(lines) != len(display_lines):
            raise ValueError(
                f"chunk_summaries: text has {len(lines)} lines but display_text has "
                f"{len(display_lines)} lines — they must match"
            )

        total_lines = len(lines)
        nodes: list[ChunkNode] = []

        lines_per_node = self._summary_lines_per_node
        for lineID in range(0, total_lines, lines_per_node):
            nid = str(uuid.uuid4())
            content = '\n'.join(lines[lineID:lineID+lines_per_node])
            display_content = '\n'.join(display_lines[lineID:lineID+lines_per_node])
            nodes.append(
                ChunkNode(
                    node_id=nid,
                    doc_id=doc_id,
                    content=content,
                    display_content=display_content,
                    token_count=self.count_tokens(display_content),
                    is_leaf=False,
                    is_root=False,
                    children=children[lineID:lineID+lines_per_node]
                )
            )
        
        return nodes

    def count_tokens(self, text: str) -> int:
        return _count_tokens(text, self._enc)
