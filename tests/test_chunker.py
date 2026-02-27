import pytest
from src.melode_kg.config import AppConfig
from src.melode_kg.chunker import Chunker


@pytest.fixture
def cfg():
    c = AppConfig()
    c.chunk.max_tokens = 100
    c.chunk.overlap_tokens = 10
    return c


def test_short_doc_is_leaf_and_root(cfg):
    chunker = Chunker(cfg)
    nodes = chunker.chunk_document("doc1", "Short document.")
    assert len(nodes) == 1
    assert nodes[0].is_leaf
    assert nodes[0].is_root
    assert nodes[0].doc_id == "doc1"


def test_long_doc_creates_hierarchy(cfg):
    # Generate text clearly exceeding max_tokens
    text = "\n\n".join(
        [f"# Section {i}\n" + ("word " * 50) for i in range(5)]
    )
    chunker = Chunker(cfg)
    nodes = chunker.chunk_document("doc2", text)
    assert len(nodes) > 1
    roots = [n for n in nodes if n.is_root]
    leaves = [n for n in nodes if n.is_leaf]
    assert len(roots) == 1
    assert len(leaves) >= 1


def test_heading_split():
    cfg = AppConfig()
    cfg.chunk.max_tokens = 50
    cfg.chunk.overlap_tokens = 5
    chunker = Chunker(cfg)
    text = "# H1\n" + "word " * 40 + "\n## H2\n" + "word " * 40
    nodes = chunker.chunk_document("doc3", text)
    assert any(n.heading_level > 0 for n in nodes if n.is_leaf)
