import time
import pytest
import numpy as np
from unittest.mock import MagicMock
from src.melode_kg.trainer import SignalCollector, TrainingSignal


@pytest.fixture
def mock_db():
    db = MagicMock()
    db.get_accesses_after.return_value = []
    return db


class TestSignalCollector:
    def test_produces_signals_from_sequential_accesses(self, mock_db):
        now = time.time()
        mock_db.get_accesses_after.return_value = [
            {"id": 1, "session_id": "s1", "node_id": "a", "accessed_at": now, "action_type": "jump"},
            {"id": 2, "session_id": "s1", "node_id": "b", "accessed_at": now + 10, "action_type": "traverse"},
            {"id": 3, "session_id": "s1", "node_id": "c", "accessed_at": now + 25, "action_type": "traverse"},
        ]
        collector = SignalCollector(mock_db, max_delta_t=300.0)
        signals = collector.collect()

        assert len(signals) == 2
        assert signals[0].node_a == "a"
        assert signals[0].node_b == "b"
        assert abs(signals[0].delta_t - 10.0) < 0.01
        assert signals[1].node_a == "b"
        assert signals[1].node_b == "c"
        assert abs(signals[1].delta_t - 15.0) < 0.01

    def test_filters_signals_exceeding_max_delta_t(self, mock_db):
        now = time.time()
        mock_db.get_accesses_after.return_value = [
            {"id": 1, "session_id": "s1", "node_id": "a", "accessed_at": now, "action_type": "jump"},
            {"id": 2, "session_id": "s1", "node_id": "b", "accessed_at": now + 500, "action_type": "traverse"},
        ]
        collector = SignalCollector(mock_db, max_delta_t=300.0)
        signals = collector.collect()

        assert len(signals) == 0

    def test_groups_by_session(self, mock_db):
        now = time.time()
        mock_db.get_accesses_after.return_value = [
            {"id": 1, "session_id": "s1", "node_id": "a", "accessed_at": now, "action_type": "jump"},
            {"id": 2, "session_id": "s2", "node_id": "x", "accessed_at": now + 5, "action_type": "jump"},
            {"id": 3, "session_id": "s1", "node_id": "b", "accessed_at": now + 10, "action_type": "traverse"},
            {"id": 4, "session_id": "s2", "node_id": "y", "accessed_at": now + 12, "action_type": "traverse"},
        ]
        collector = SignalCollector(mock_db, max_delta_t=300.0)
        signals = collector.collect()

        assert len(signals) == 2
        s1_signals = [s for s in signals if s.session_id == "s1"]
        s2_signals = [s for s in signals if s.session_id == "s2"]
        assert len(s1_signals) == 1
        assert s1_signals[0].node_a == "a"
        assert s1_signals[0].node_b == "b"
        assert len(s2_signals) == 1
        assert s2_signals[0].node_a == "x"
        assert s2_signals[0].node_b == "y"

    def test_empty_access_log_returns_no_signals(self, mock_db):
        mock_db.get_accesses_after.return_value = []
        collector = SignalCollector(mock_db, max_delta_t=300.0)
        signals = collector.collect()
        assert signals == []

    def test_single_access_returns_no_signals(self, mock_db):
        now = time.time()
        mock_db.get_accesses_after.return_value = [
            {"id": 1, "session_id": "s1", "node_id": "a", "accessed_at": now, "action_type": "jump"},
        ]
        collector = SignalCollector(mock_db, max_delta_t=300.0)
        signals = collector.collect()
        assert signals == []

    def test_last_processed_id_advances(self, mock_db):
        now = time.time()
        mock_db.get_accesses_after.return_value = [
            {"id": 10, "session_id": "s1", "node_id": "a", "accessed_at": now, "action_type": "jump"},
            {"id": 15, "session_id": "s1", "node_id": "b", "accessed_at": now + 5, "action_type": "traverse"},
        ]
        collector = SignalCollector(mock_db, max_delta_t=300.0)
        collector.collect()
        assert collector._last_processed_id == 15

        # Second call should use the new cursor
        mock_db.get_accesses_after.return_value = []
        collector.collect()
        mock_db.get_accesses_after.assert_called_with(15)
