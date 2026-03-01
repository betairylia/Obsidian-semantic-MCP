import numpy as np
import pytest
from src.melode_kg.embedding import VectorIndex


def _rand_vec(dim=768):
    v = np.random.randn(dim).astype(np.float32)
    return v / np.linalg.norm(v)


@pytest.fixture
def index(tmp_path):
    idx = VectorIndex(dim=768, path=str(tmp_path / "test.db"))
    idx.load_or_create()
    yield idx
    idx.close()


def test_add_and_search(index):
    v1 = _rand_vec()
    index.add("node1", v1)
    results = index.search(v1, k=1)
    assert len(results) == 1
    assert results[0][0] == "node1"
    assert results[0][1] > 0.99


def test_remove(index):
    v1, v2 = _rand_vec(), _rand_vec()
    index.add("n1", v1)
    index.add("n2", v2)
    index.remove(["n1"])
    results = index.search(v1, k=5)
    ids = [r[0] for r in results]
    assert "n1" not in ids


def test_add_batch(index):
    items = [(f"node_{i}", _rand_vec()) for i in range(5)]
    index.add_batch(items)
    assert index.size == 5
    results = index.search(items[0][1], k=1)
    assert results[0][0] == "node_0"


def test_get_vector(index):
    v1 = _rand_vec()
    index.add("node1", v1)
    retrieved = index.get_vector("node1")
    assert retrieved is not None
    assert np.allclose(v1, retrieved, atol=1e-5)
    assert index.get_vector("nonexistent") is None


def test_roundtrip(tmp_path):
    path = str(tmp_path / "persist.db")
    idx = VectorIndex(dim=768, path=path)
    idx.load_or_create()
    vecs = [(f"node_{i}", _rand_vec()) for i in range(5)]
    idx.add_batch(vecs)
    idx.close()

    idx2 = VectorIndex(dim=768, path=path)
    idx2.load_or_create()
    assert idx2.size == 5
    results = idx2.search(vecs[0][1], k=1)
    assert results[0][0] == "node_0"
    idx2.close()
