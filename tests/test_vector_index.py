import numpy as np
import pytest
from src.melode_kg.embedding import VectorIndex


def _rand_vec(dim=768):
    v = np.random.randn(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_add_and_search():
    idx = VectorIndex(dim=768)
    v1 = _rand_vec()
    idx.add("node1", v1)
    results = idx.search(v1, k=1)
    assert len(results) == 1
    assert results[0][0] == "node1"
    assert results[0][1] > 0.99


def test_remove():
    idx = VectorIndex(dim=768)
    v1, v2 = _rand_vec(), _rand_vec()
    idx.add("n1", v1)
    idx.add("n2", v2)
    idx.remove(["n1"])
    results = idx.search(v1, k=5)
    ids = [r[0] for r in results]
    assert "n1" not in ids


def test_roundtrip(tmp_path):
    idx = VectorIndex(dim=768, path=str(tmp_path / "test.index"))
    vecs = [(_rand_vec(), f"node_{i}") for i in range(5)]
    for v, nid in vecs:
        idx.add(nid, v)
    idx.save()

    idx2 = VectorIndex(dim=768, path=str(tmp_path / "test.index"))
    idx2.load_or_create()
    assert idx2.size == 5
    q = vecs[0][0]
    results = idx2.search(q, k=1)
    assert results[0][0] == "node_0"
