from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field


class ChunkConfig(BaseModel):
    max_tokens: int = 1024
    overlap_tokens: int = 64
    tiktoken_model: str = "cl100k_base"
    summary_lines_per_node: int = 20


class EmbeddingConfig(BaseModel):
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    generate_model: str = "gemma3:4b"
    embed_dim: int = 768


class WeightModelConfig(BaseModel):
    hidden1: int = 128
    hidden2: int = 64
    learning_rate: float = 0.001
    checkpoint_every: int = 100


class EdgeCacheConfig(BaseModel):
    flush_interval_sec: float = 30.0


class TrainerConfig(BaseModel):
    tau: float = 60.0
    max_delta_t: float = 300.0
    neg_samples: int = 5
    lambda_neg: float = 0.5
    mu_suppress: float = 0.3
    train_interval_sec: float = 60.0


class WeightConfig(BaseModel):
    weight_trainable: float = 0.5
    weight_link: float = 0.5
    weight_cutoff_high: float = 1.0
    score_cutoff: float = 0.5
    related_top_k: int = 20


class RetrievalConfig(BaseModel):
    vector_candidates: int = 100
    default_k: int = 10
    fresh_halflife_hours: float = 24.0
    fresh_boost_weight: float = 0.3


class WatcherConfig(BaseModel):
    debounce_sec: float = 2.0
    extensions: list[str] = Field(default_factory=lambda: [".md"])


class AppConfig(BaseModel):
    vault_path: str = "."
    data_dir: str = "data"

    chunk: ChunkConfig = Field(default_factory=ChunkConfig)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)
    weight_model: WeightModelConfig = Field(default_factory=WeightModelConfig)
    edge_cache: EdgeCacheConfig = Field(default_factory=EdgeCacheConfig)
    trainer: TrainerConfig = Field(default_factory=TrainerConfig)
    weight: WeightConfig = Field(default_factory=WeightConfig)
    retrieval: RetrievalConfig = Field(default_factory=RetrievalConfig)
    watcher: WatcherConfig = Field(default_factory=WatcherConfig)

    @property
    def db_path(self) -> Path:
        return Path(self.data_dir) / "kg.db"

    @property
    def milvus_path(self) -> Path:
        return Path(self.data_dir) / "milvus_vectors.db"

    @property
    def checkpoint_path(self) -> Path:
        return Path(self.data_dir) / "weight_model.pt"


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    p = Path(path)
    if p.exists():
        with open(p) as f:
            data = yaml.safe_load(f) or {}
        return AppConfig(**data)
    return AppConfig()
