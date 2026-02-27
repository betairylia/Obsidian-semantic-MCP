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
    async def test_logs_result_node_ids_not_query_string(self, engine, mock_index, mock_db):
        now = time.time()
        mock_index.search.return_value = [("node1", 0.9)]
        mock_db.get_nodes_batch.return_value = {
            "node1": {"node_id": "node1", "content": "content1", "description": "desc1", "is_leaf": 1, "is_root": 0, "doc_id": "d1", "created_at": now, "token_count": 10},
        }

        await engine.query("test query", k=5)

        # Should log actual node_id, not "query:test query"
        log_calls = mock_db.log_access.call_args_list
        assert len(log_calls) == 1
        _, node_id, action = log_calls[0][0]
        assert node_id == "node1"
        assert not node_id.startswith("query:")
        assert action == "jump"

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
        mock_edge_cache.get_neighbors.return_value = []

        result = await engine.get_node_detail("n1")
        assert result["node_id"] == "n1"
        assert result["content"] == "hello world"
        assert "neighbors" in result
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
        mock_edge_cache.get_neighbors.return_value = []

        await engine.get_node_detail("n1", session_id="sess1")
        mock_db.log_access.assert_called_once_with("sess1", "n1", "traverse")
        mock_db.touch_node.assert_called_once_with("n1")
