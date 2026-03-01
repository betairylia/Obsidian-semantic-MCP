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


def test_adjacency_index_consistency(cache):
    """Adjacency index stays in sync with the canonical _cache."""
    cache.set("a", "b", 0.5)
    cache.set("a", "c", 0.8)
    cache.set("b", "d", 0.3)

    # get_all_neighbor_ids uses _adj
    assert set(cache.get_all_neighbor_ids("a")) == {"b", "c"}
    assert set(cache.get_all_neighbor_ids("b")) == {"a", "d"}
    assert set(cache.get_all_neighbor_ids("d")) == {"b"}
    assert cache.get_all_neighbor_ids("z") == []


def test_adjacency_index_load_from_db():
    """Adjacency index is populated correctly from DB load."""
    db = MagicMock()
    db.get_all_edges.return_value = [
        {"source_id": "x", "target_id": "y", "weight": 0.9},
        {"source_id": "x", "target_id": "z", "weight": 0.4},
    ]
    c = EdgeCache(db, flush_interval=9999)
    c.load_from_db()

    neighbors = c.get_neighbors("x", top_k=10)
    assert len(neighbors) == 2
    assert neighbors[0] == ("y", 0.9)
    assert neighbors[1] == ("z", 0.4)

    assert set(c.get_all_neighbor_ids("y")) == {"x"}


def test_adjacency_index_update_weight(cache):
    """Updating an edge weight is reflected in adjacency index."""
    cache.set("a", "b", 0.5)
    cache.set("a", "b", 0.9)  # update same edge

    neighbors = cache.get_neighbors("a", top_k=10)
    assert len(neighbors) == 1
    assert neighbors[0] == ("b", 0.9)


def test_add_link_and_has_link(cache):
    """Structural links are symmetric."""
    cache.add_link("a", "b")
    assert cache.has_link("a", "b")
    assert cache.has_link("b", "a")
    assert not cache.has_link("a", "c")


def test_get_link_neighbors(cache):
    cache.add_link("a", "b")
    cache.add_link("a", "c")
    neighbors = cache.get_link_neighbors("a")
    assert neighbors == {"b", "c"}
    assert cache.get_link_neighbors("d") == set()


def test_remove_links_for_node(cache):
    cache.add_link("a", "b")
    cache.add_link("a", "c")
    cache.add_link("b", "c")
    cache.remove_links_for_node("a")
    assert not cache.has_link("a", "b")
    assert not cache.has_link("a", "c")
    # b-c link should still exist
    assert cache.has_link("b", "c")


def test_remove_node_clears_links(cache):
    """remove_node should also clear structural links."""
    cache.set("a", "b", 0.5)
    cache.add_link("a", "b")
    cache.remove_node("a")
    assert cache.get("a", "b") == 0.0
    assert not cache.has_link("a", "b")


def test_load_links_from_db():
    db = MagicMock()
    db.get_all_edges.return_value = []
    db.get_all_node_links.return_value = [
        {"source_id": "x", "target_id": "y"},
        {"source_id": "y", "target_id": "z"},
    ]
    c = EdgeCache(db, flush_interval=9999)
    c.load_from_db()
    c.load_links_from_db()
    assert c.has_link("x", "y")
    assert c.has_link("y", "x")
    assert c.has_link("y", "z")
    assert not c.has_link("x", "z")


def test_adjacency_get_neighbors_performance(cache):
    """get_neighbors on 10k edges should be fast (O(degree) not O(n))."""
    # Insert 10k edges: node_0 -- node_i for i in 1..100, plus 9900 unrelated edges
    for i in range(1, 101):
        cache.set("node_0", f"node_{i}", round(i / 100, 4))
    for i in range(101, 10001):
        cache.set(f"other_{i}", f"other_{i+10000}", 0.1)

    start = time.perf_counter()
    for _ in range(1000):
        result = cache.get_neighbors("node_0", top_k=10)
    elapsed = time.perf_counter() - start

    assert len(result) == 10
    # 1000 lookups should complete well under 1 second with O(degree) index
    assert elapsed < 1.0, f"get_neighbors took {elapsed:.3f}s for 1000 calls (too slow)"
