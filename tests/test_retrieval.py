import time
import pytest
import numpy as np
from unittest.mock import MagicMock, AsyncMock
from src.melode_kg.retrieval import RetrievalEngine, Advertisement
from src.melode_kg.config import AppConfig


@pytest.fixture
def cfg():
    return AppConfig()


@pytest.fixture
def mock_db():
    db = MagicMock()
    db.log_access = MagicMock()
    db.touch_node = MagicMock()
    db.get_children.return_value = []
    db.get_document.return_value = {"file_path": "test.md"}
    return db


@pytest.fixture
def mock_index():
    index = MagicMock()
    return index


@pytest.fixture
def mock_embed():
    embed = AsyncMock()
    embed.embed.return_value = np.ones(768, dtype=np.float32) / np.sqrt(768)
    return embed


@pytest.fixture
def mock_edge_cache():
    cache = MagicMock()
    cache.get_neighbors.return_value = []
    cache.get_link_neighbors.return_value = set()
    cache.get.return_value = 0.0
    cache.has_link.return_value = False
    return cache


@pytest.fixture
def engine(cfg, mock_db, mock_index, mock_embed, mock_edge_cache):
    return RetrievalEngine(cfg, mock_db, mock_index, mock_embed, mock_edge_cache)


class TestQuery:
    @pytest.mark.asyncio
    async def test_returns_sorted_results(self, engine, mock_index, mock_db):
        now = time.time()
        mock_index.search.return_value = [
            ("node1", 0.5),
            ("node2", 0.9),
            ("node3", 0.7),
        ]
        mock_db.get_nodes_batch.return_value = {
            "node1": {"node_id": "node1", "content": "content1", "description": "desc1", "is_leaf": 1, "is_root": 0, "doc_id": "d1", "created_at": now, "token_count": 10},
            "node2": {"node_id": "node2", "content": "content2", "description": "desc2", "is_leaf": 1, "is_root": 0, "doc_id": "d1", "created_at": now, "token_count": 20},
            "node3": {"node_id": "node3", "content": "content3", "description": "desc3", "is_leaf": 0, "is_root": 0, "doc_id": "d1", "created_at": now, "token_count": 15},
        }

        results = await engine.query("test query", k=3)
        assert len(results) == 3
        # Should be sorted by score descending
        assert results[0].score >= results[1].score >= results[2].score
        # Highest raw score was node2 (0.9)
        assert results[0].node_id == "node2"

    @pytest.mark.asyncio
    async def test_query_does_not_log_access(self, engine, mock_index, mock_db):
        """query() should not log access — only view_node does."""
        now = time.time()
        mock_index.search.return_value = [("node1", 0.9)]
        mock_db.get_nodes_batch.return_value = {
            "node1": {"node_id": "node1", "content": "content1", "description": "desc1", "is_leaf": 1, "is_root": 0, "doc_id": "d1", "created_at": now, "token_count": 10},
        }

        await engine.query("test query", k=5)
        mock_db.log_access.assert_not_called()

    @pytest.mark.asyncio
    async def test_empty_index_returns_empty(self, engine, mock_index, mock_db):
        mock_index.search.return_value = []
        mock_db.get_nodes_batch.return_value = {}
        results = await engine.query("test")
        assert results == []


class TestGetNodeDetail:
    @pytest.mark.asyncio
    async def test_returns_proper_structure(self, engine, mock_db, mock_edge_cache):
        mock_db.get_node.return_value = {
            "node_id": "n1",
            "content": "hello world",
            "description": "a greeting",
            "is_leaf": 1,
            "is_root": 0,
            "parent_id": None,
            "doc_id": "d1",
            "token_count": 5,
        }
        mock_db.get_breadcrumb.return_value = ["n1"]
        mock_db.get_child_count.return_value = 0
        mock_db.get_sibling_count.return_value = 1
        mock_db.get_children.return_value = []
        mock_db.get_nodes_batch.return_value = {}

        result = await engine.get_node_detail("n1")
        assert result["node_id"] == "n1"
        assert result["content"] == "hello world"
        assert "related" in result
        assert "children" in result

    @pytest.mark.asyncio
    async def test_missing_node_returns_error(self, engine, mock_db):
        mock_db.get_node.return_value = None
        result = await engine.get_node_detail("nonexistent")
        assert "error" in result

    @pytest.mark.asyncio
    async def test_logs_traverse_access(self, engine, mock_db, mock_edge_cache):
        mock_db.get_node.return_value = {
            "node_id": "n1",
            "content": "text",
            "description": "desc",
            "is_leaf": 1,
            "is_root": 0,
            "parent_id": None,
            "doc_id": "d1",
            "token_count": 5,
        }
        mock_db.get_breadcrumb.return_value = ["n1"]
        mock_db.get_child_count.return_value = 0
        mock_db.get_sibling_count.return_value = 1
        mock_db.get_children.return_value = []
        mock_db.get_nodes_batch.return_value = {}

        await engine.get_node_detail("n1", session_id="sess1")
        mock_db.log_access.assert_called_once_with("sess1", "n1")
        mock_db.touch_node.assert_called_once_with("n1")


class TestRelatedNodes:
    """Tests for multi-hop related node scoring."""

    def _make_engine_with_real_cache(self, cfg):
        """Create an engine with a real EdgeCache for testing multi-hop scoring."""
        from src.melode_kg.edge_cache import EdgeCache
        db = MagicMock()
        db.get_all_edges.return_value = []
        db.get_all_node_links.return_value = []
        cache = EdgeCache(db, flush_interval=9999)
        cache.load_from_db()
        cache.load_links_from_db()
        mock_index = MagicMock()
        mock_embed = AsyncMock()
        mock_db = MagicMock()
        return RetrievalEngine(cfg, mock_db, mock_index, mock_embed, cache), cache

    def test_no_neighbors_returns_empty(self, cfg):
        engine, cache = self._make_engine_with_real_cache(cfg)
        result = engine.get_related_nodes("node_a")
        assert result == []

    def test_single_hop_link(self, cfg):
        engine, cache = self._make_engine_with_real_cache(cfg)
        # Create a structural link: A -> B
        cache.add_link("node_a", "node_b")
        result = engine.get_related_nodes("node_a")
        assert len(result) == 1
        assert result[0][0] == "node_b"
        # Score = 1.0 * min(1.0, 0.5*0.0 + 0.5*1.0) = 0.5
        assert abs(result[0][1] - 0.5) < 1e-6

    def test_multi_hop_via_links(self, cfg):
        engine, cache = self._make_engine_with_real_cache(cfg)
        # Chain: A --link--> B --link--> C
        cache.add_link("node_a", "node_b")
        cache.add_link("node_b", "node_c")
        result = engine.get_related_nodes("node_a")
        result_map = {nid: score for nid, score in result}
        assert "node_b" in result_map
        # B: score = 0.5
        assert abs(result_map["node_b"] - 0.5) < 1e-6
        # C: score = 0.5 * 0.5 = 0.25, which is < cutoff 0.5 → excluded
        assert "node_c" not in result_map

    def test_combined_weight(self, cfg):
        engine, cache = self._make_engine_with_real_cache(cfg)
        # Both trained weight and link for A -> B
        cache.set("node_a", "node_b", 0.8)
        cache.add_link("node_a", "node_b")
        result = engine.get_related_nodes("node_a")
        assert len(result) == 1
        # w = min(1.0, 0.5*0.8 + 0.5*1.0) = min(1.0, 0.9) = 0.9
        assert abs(result[0][1] - 0.9) < 1e-6

    def test_per_edge_cutoff(self, cfg):
        engine, cache = self._make_engine_with_real_cache(cfg)
        # Trained edge with low weight, no link
        cache.set("node_a", "node_b", 0.3)
        result = engine.get_related_nodes("node_a")
        # w = min(1.0, 0.5*0.3 + 0.5*0.0) = 0.15 < 0.5 cutoff
        assert result == []

    def test_best_path_wins(self, cfg):
        engine, cache = self._make_engine_with_real_cache(cfg)
        # A --link--> B (score 0.5)
        # A --link--> C --link--> B (score 0.5 * 0.5 = 0.25)
        # Best path to B is direct
        cache.add_link("node_a", "node_b")
        cache.add_link("node_a", "node_c")
        cache.add_link("node_c", "node_b")
        result = engine.get_related_nodes("node_a")
        result_map = {nid: score for nid, score in result}
        assert "node_b" in result_map
        assert abs(result_map["node_b"] - 0.5) < 1e-6
