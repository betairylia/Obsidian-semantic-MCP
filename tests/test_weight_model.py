import numpy as np
import pytest
from src.melode_kg.config import AppConfig
from src.melode_kg.weight_model import WeightModel


@pytest.fixture
def model():
    cfg = AppConfig()
    cfg.embedding.embed_dim = 64  # small for tests
    cfg.weight_model.hidden1 = 16
    cfg.weight_model.hidden2 = 8
    return WeightModel(cfg)


def _rand(dim=64):
    v = np.random.randn(dim).astype(np.float32)
    return v / np.linalg.norm(v)


def test_forward_pass(model):
    ei, ej = _rand(), _rand()
    w = model.predict(ei, ej)
    assert 0.0 <= w <= 1.0


def test_symmetry(model):
    ei, ej = _rand(), _rand()
    assert abs(model.predict(ei, ej) - model.predict(ej, ei)) < 1e-5


def test_checkpoint_roundtrip(model, tmp_path):
    model._checkpoint_path = str(tmp_path / "model.pt")
    ei, ej = _rand(), _rand()
    w_before = model.predict(ei, ej)
    model.save_checkpoint()

    model2 = WeightModel(AppConfig())
    model2._checkpoint_path = model._checkpoint_path
    # Set same architecture
    model2._dim = model._dim
    from src.melode_kg.weight_model import WeightMLP
    cfg = AppConfig()
    cfg.embedding.embed_dim = 64
    cfg.weight_model.hidden1 = 16
    cfg.weight_model.hidden2 = 8
    model2.model = WeightMLP(64, 16, 8)
    model2.load_checkpoint()
    w_after = model2.predict(ei, ej)
    assert abs(w_before - w_after) < 1e-5


def test_train_step_changes_weight(model):
    ei, ej = _rand(), _rand()
    w_before = model.predict(ei, ej)
    for _ in range(5):
        model.train_step(
            ei=ei, ej=ej, strength=1.0,
            neg_embeddings=[_rand()],
            suppress_embeddings=[],
            lambda_neg=0.1,
            mu_suppress=0.0,
        )
    w_after = model.predict(ei, ej)
    # Weight should have shifted (higher after positive training)
    assert w_after != w_before
