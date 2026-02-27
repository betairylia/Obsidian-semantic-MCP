import time
import pytest
from unittest.mock import MagicMock
from src.melode_kg.edge_cache import EdgeCache


@pytest.fixture
def cache():
    db = MagicMock()
    db.get_all_edges.return_value = []
    c = EdgeCache(db, flush_interval=9999)
    c.load_from_db()
    return c


def test_set_get(cache):
    cache.set("a", "b", 0.7)
    assert abs(cache.get("a", "b") - 0.7) < 1e-6
    # Symmetric key
    assert abs(cache.get("b", "a") - 0.7) < 1e-6


def test_get_neighbors(cache):
    cache.set("a", "b", 0.9)
    cache.set("a", "c", 0.5)
    cache.set("a", "d", 0.1)
    neighbors = cache.get_neighbors("a", top_k=2)
    ids = [n[0] for n in neighbors]
    assert ids[0] == "b"  # highest weight first
    assert len(neighbors) == 2


def test_flush_calls_db(cache):
    cache.set("x", "y", 0.42)
    cache.flush_to_db()
    cache._db.upsert_edge.assert_called()
    cache._db.commit.assert_called()
