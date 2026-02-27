# Melode Knowledge-Graph RAG Implementation Plan

**Project**: Knowledge-Graph Based RAG for Melode's Memory System
**Version**: 1.0
**Created**: 2026-02-27
**Target**: Fast iterative implementation with local infrastructure

---

## Executive Summary

Build a **self-learning knowledge graph** that:
- Chunks vault documents into semantic leaves with embeddings
- Learns node relationships via spike-timing-dependent plasticity (sequential access)
- Provides advertisement lists recommending related nodes to LLM
- Supports "fresh" (time-decay) and "persistent" (long-term) retrieval channels
- Trains weight function `W_ij = f_w(e_i, e_j; θ)` on-the-fly with SGD mini-batches

**Scale Target**: 10-100k leaf chunks (manageable locally with SQLite + numpy)
**MVP Philosophy**: Get core retrieval + training loop working; integrate later.

---

## Phase 1: Core Infrastructure (Week 1)

### 1.1 Project Structure
```
melode-kg-rag/
├── src/
│   ├── __init__.py
│   ├── config.py              # Configuration (chunk size, model paths, etc.)
│   ├── chunker.py             # Document → chunks + metadata
│   ├── embedding.py           # Ollama embedding client
│   ├── storage.py             # SQLite schema + CRUD
│   ├── graph.py               # Graph construction, traversal
│   ├── weight_function.py     # Learnable W_ij model
│   ├── training.py            # SGD mini-batch training
│   ├── retrieval.py           # Query → advertisement list
│   ├── mcp_server.py          # MCP server interface
│   └── utils.py
├── tests/
│   ├── test_chunker.py
│   ├── test_embedding.py
│   ├── test_graph.py
│   └── test_training.py
├── config.yaml
└── README.md
```

### 1.2 Configuration Schema (`config.yaml`)
```yaml
# Chunking
chunk_size_tokens: 512          # Max tokens per leaf chunk
chunk_overlap_tokens: 64        # Overlap between consecutive chunks
markdown_split_weight: 1.0      # Prefer splitting on h1/h2/h3
chunk_description_model: "llama2"  # Or similar local model

# Embedding
embedding_model: "nomic-embed-text"  # Fast local model via ollama
ollama_base_url: "http://localhost:11434"
embedding_dim: 384

# Storage
db_path: "~/.melode/kg.db"
max_chunks: 100000

# Weight Function
weight_hidden_dim: 128
weight_learning_rate: 0.01
weight_train_batch_size: 16
weight_update_interval_seconds: 30  # Cache update frequency

# Retrieval
ad_list_length: 5               # Top K recommendations
fresh_decay_halflife_hours: 24  # Time-based weight decay
persistent_weight_threshold: 0.1  # Min weight to include in ads

# Training Signal
min_training_samples: 8         # Mini-batch threshold before training step
```

### 1.3 SQLite Schema
```sql
-- Nodes (documents + chunks)
CREATE TABLE nodes (
    node_id TEXT PRIMARY KEY,
    doc_id TEXT,                    -- Parent document
    node_type TEXT,                 -- 'leaf', 'summary', 'root'
    content TEXT,                   -- Raw text
    embedding BLOB,                 -- numpy array (float32), pickle format
    one_sentence_description TEXT,
    chunk_tokens INT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    last_accessed_at TIMESTAMP,
    markdown_level INT              -- 0 (root), 1 (h1), 2 (h2), 3 (h3), 4+ (leaf)
);

-- Edge Weights (sparse cache)
CREATE TABLE edges (
    source_id TEXT,
    target_id TEXT,
    weight_persistent REAL DEFAULT 0.0,
    weight_fresh REAL DEFAULT 0.0,
    last_updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY (source_id, target_id)
);

-- Training Signal Log
CREATE TABLE training_signals (
    signal_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT,
    accessed_node_id TEXT,
    queried_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    previous_node_id TEXT,         -- For sequential plasticity
    channel TEXT                   -- 'fresh' or 'persistent'
);

-- Weight Function Parameters
CREATE TABLE weight_function (
    param_name TEXT PRIMARY KEY,
    param_value BLOB,              -- Pickle format
    updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
```

### 1.4 Core Classes & Interfaces

**`embedding.py`**: Ollama client
```python
class EmbeddingClient:
    def __init__(self, base_url: str, model: str, dim: int):
        # Connect to ollama, cache embeddings

    def embed(self, text: str) -> np.ndarray:
        # Return embedding vector

    def batch_embed(self, texts: List[str]) -> np.ndarray:
        # Batch embedding
```

**`chunker.py`**: Document → chunks with markdown awareness
```python
class Chunker:
    def __init__(self, max_tokens: int, overlap_tokens: int,
                 markdown_weight: float):
        # Parse markdown structure, prefer splitting on headers

    def chunk(self, doc_id: str, text: str) -> List[ChunkNode]:
        # Returns list of chunks with metadata (markdown_level, bounds)
        # Applies overlapping
```

**`graph.py`**: Node management & traversal
```python
class KnowledgeGraph:
    def __init__(self, db_path: str, embedding_client: EmbeddingClient):
        # SQLite backend, lazy-load edges

    def add_document(self, doc_id: str, text: str):
        # 1. Chunk document
        # 2. Compute embeddings + descriptions
        # 3. Build tree (leaf → summary → root if needed)
        # 4. Insert into DB

    def get_neighborhood(self, node_id: str, k: int = 5) -> List[str]:
        # Return top-k similar nodes (by cached weight or semantic sim)

    def traverse(self, node_id: str) -> List[str]:
        # Walk graph edges, return advertisement list
```

**`weight_function.py`**: Learnable W_ij
```python
class WeightFunction:
    def __init__(self, embedding_dim: int, hidden_dim: int):
        # MLP: (e_i concat e_j) → hidden → 1
        # Simple: W_ij = sigmoid(MLP(concat(e_i, e_j)))
        # Or: learnable attention layer

    def forward(self, e_i: np.ndarray, e_j: np.ndarray) -> float:
        # Compute W_ij

    def batch_forward(self, embeddings: Dict[str, np.ndarray],
                     pairs: List[Tuple[str, str]]) -> np.ndarray:
        # Compute all weights for a batch of pairs

    def save(self, path: str):
        # Pickle parameters

    def load(self, path: str):
        # Unpickle parameters
```

**`training.py`**: SGD mini-batch learning
```python
class WeightTrainer:
    def __init__(self, weight_fn: WeightFunction, learning_rate: float):
        # SGD optimizer

    def process_signal(self, signal: TrainingSignal):
        # Add to mini-batch buffer

    def train_step(self, signals: List[TrainingSignal]):
        # 1. Get embeddings for accessed nodes
        # 2. Compute loss: increase weight for accessed pairs, decrease others
        # 3. SGD backward pass
        # 4. Update weight cache in DB
```

**`retrieval.py`**: Query → advertisement list
```python
class RetrievalEngine:
    def __init__(self, graph: KnowledgeGraph, weight_fn: WeightFunction):
        pass

    def retrieve(self, query_text: str, channel: str = 'persistent',
                 k: int = 5) -> List[Advertisement]:
        # 1. Embed query
        # 2. Semantic search (top similar nodes)
        # 3. For each node, compute recommendations:
        #    - persistent: use W_ij weights
        #    - fresh: blend W_ij + time decay
        # 4. Return advertisement list (node_id + description)

    def record_access(self, node_id: str, session_id: str, channel: str):
        # Log training signal
```

---

## Phase 2: Document Ingestion (Week 1-2)

### 2.1 Pipeline
1. Watch vault for new/modified files
2. For each file:
   - Parse markdown (extract h1/h2/h3 structure)
   - Call `Chunker.chunk()`
   - Compute embeddings + descriptions (batch)
   - Build node hierarchy
   - Insert into graph

### 2.2 Chunking Strategy (Hybrid)
- Prefer splitting on `# h1`, `## h2`, `### h3` markers
- If section > `L_c` tokens:
  - Split further on content boundaries (paragraphs, code blocks)
  - Assign markdown_level weights to influence future training
- Apply overlapping: last 64 tokens of chunk i = first 64 of chunk i+1

### 2.3 One-Sentence Descriptions
- Use local LLM: prompt "Summarize in one sentence: {chunk_text}"
- Cache results, regenerate only on updates

### 2.4 Hierarchy Building
- Leaf chunks are direct outputs of chunker
- If document > L_c:
  - Create summary node listing all children + descriptions
  - If summary > L_c, recurse
  - Compute parent embedding as mean of children embeddings
  - Store tree structure in DB

---

## Phase 3: Weight Learning (Week 2)

### 3.1 Weight Function Design
**Option A: Simple MLP** (recommended for speed)
```python
# Input: (e_i ⊕ e_j) [concat, 2*embedding_dim]
# Hidden: 128 units, ReLU
# Output: 1 unit, sigmoid → [0, 1]
```

**Option B: Learnable Attention**
```python
# Compute attention score: (e_i^T W e_j) / sqrt(d)
# More interpretable, but slightly slower
```

→ **Pick Option A (MLP)** for MVP — simpler, faster to train.

### 3.2 Training Signal Capture
- **Spike-timing-dependent plasticity**: When node A is accessed, then node B within Δt (e.g., same response), increase W_AB
- **Log format**:
  ```
  {
    session_id: str,
    accessed_node_id: str,
    previous_node_id: str | None,  # Node accessed immediately before
    queried_at: timestamp,
    channel: 'fresh' | 'persistent'
  }
  ```
- **Storage**: SQLite `training_signals` table (append-only)

### 3.3 Loss Function & SGD
**Training goal**: Learn W_ij such that sequential accesses have high weight, random pairs have low weight.

**Loss**:
```
L = -log(W_AB) + λ * Σ_C≠B log(1 - W_AC)
```
- Positive pair (A→B): increase W_AB
- Negative pairs (A→C, C≠B): suppress W_AC
- λ = regularization weight (e.g., 0.1)

**SGD**:
- Batch size: 16 (positive + negative pairs)
- Learning rate: 0.01 (tune later)
- Optimizer: Adam (momentum helps)
- **Update frequency**: Once we have ≥8 training signals, run one SGD step
- **Cache update**: Every 30 seconds, compute all weights and store in edges table (background thread)

### 3.4 Fresh Channel: Time Decay
- Nodes get boost based on `(now - last_accessed_time)`
- Parametric: `w_fresh(age) = w_persistent * exp(-age / halflife)`
- Halflife: 24 hours (configurable)
- Computed on-the-fly during retrieval (no weight storage)

---

## Phase 4: Retrieval & MCP Server (Week 2-3)

### 4.1 Retrieval Pipeline
```python
def retrieve(query_text, channel='persistent', k=5):
    # 1. Embed query
    query_emb = embedding_client.embed(query_text)

    # 2. Semantic search: find top-10 similar nodes
    similar_nodes = db.search_by_embedding(query_emb, limit=10)

    # 3. For each similar node, compute advertisement list
    ads = []
    for node in similar_nodes:
        neighbors = graph.get_neighborhood(node, k=k, channel=channel)
        ads.append({
            'node_id': node,
            'description': node.description,
            'recommendations': neighbors
        })

    # 4. Return top-5 ads
    return ads[:5]
```

### 4.2 Advertisement Format (Output to LLM)
```
[Advertisement List]
• Node A: "Brief description of A"
  → Related: B, C, D
• Node E: "Brief description of E"
  → Related: F, G
...
```

### 4.3 MCP Server Interface
Expose via MCP server:
```python
class MelodeKGRagServer:
    def retrieve(query: str, channel: str, k: int) -> Dict:
        # Return advertisement list

    def access(node_id: str, session_id: str, channel: str) -> None:
        # Record training signal

    def add_document(doc_id: str, text: str) -> None:
        # Ingest new document

    def get_node(node_id: str) -> Dict:
        # Return node details (for LLM exploration)
```

---

## Phase 5: Integration & Testing (Week 3)

### 5.1 Integration Points
1. **Haiku subagent**: Instead of generic vault search, call `retrieve(prompt, channel='fresh')`
2. **System prompt auto-injection**: (Later phase) Append advertisement list to system prompt
3. **Training loop**: On each LLM response, capture which nodes were accessed → train weight function

### 5.2 Testing Strategy
- **Unit tests**: Chunker, embedding, graph CRUD
- **Integration tests**: End-to-end ingestion + retrieval
- **Scale test**: Ingest 1000 documents, measure query latency
- **Training test**: Verify weight function learns positive pairs > negative

### 5.3 Metrics to Track
- Query latency (target: <500ms for retrieval)
- Weight function loss (should decrease over time)
- Hit rate: % of LLM accesses that match top-k recommendations

---

## Phase 6: Optimization & Tuning (Week 4+)

### 6.1 Performance Tuning
- **Embedding caching**: Pre-compute embeddings for all chunks
- **Weight cache**: Background thread updates edge weights every 30s
- **Lazy loading**: Only load edges on-demand

### 6.2 Hyperparameter Tuning
- Chunk size, overlap size
- Weight learning rate, batch size
- Time decay halflife
- Ad list length (k)

### 6.3 Future Enhancements
- Multi-hop traversal (follow high-weight edges recursively)
- Semantic search refinement (active learning on user feedback)
- Persistent weight persistence across sessions (save/load)

---

## Implementation Checklist

### Week 1
- [ ] Project structure + config system
- [ ] SQLite schema + initialization
- [ ] Embedding client (ollama integration)
- [ ] Chunker (markdown-aware)
- [ ] Graph CRUD operations
- [ ] Basic tests

### Week 2
- [ ] Weight function (MLP)
- [ ] Training pipeline (SGD + loss)
- [ ] Training signal capture
- [ ] Fresh channel (time decay)
- [ ] Retrieval engine
- [ ] Integration tests

### Week 3
- [ ] MCP server wrapper
- [ ] End-to-end testing
- [ ] Performance profiling
- [ ] Document: usage guide

### Week 4+
- [ ] Tuning + optimization
- [ ] Integration with Haiku subagent
- [ ] System prompt injection
- [ ] Monitoring

---

## Code Entry Points

**Main entry point** (`main.py`):
```python
from src.graph import KnowledgeGraph
from src.embedding import EmbeddingClient
from src.retrieval import RetrievalEngine
from src.training import WeightTrainer
from src.mcp_server import MelodeKGRagServer

# Initialize
client = EmbeddingClient(config.ollama_url, config.embedding_model)
graph = KnowledgeGraph(config.db_path, client)
retrieval = RetrievalEngine(graph, weight_fn)
trainer = WeightTrainer(weight_fn, config.learning_rate)
server = MelodeKGRagServer(graph, retrieval, trainer)

# Start MCP server
server.start()
```

---

## Questions for Next Steps

1. **Embedding cost**: Ollama is local, so no API costs. Are you comfortable pre-computing embeddings for all chunks upfront, or prefer lazy computation?
2. **Training data**: When should training start? After first 100 signals? 1000?
3. **MCP integration**: Should this be a separate process (MCP server) or embedded in Melode's main agent loop?
4. **Vault watching**: Should the system automatically detect new vault files and ingest them, or manual trigger for now?

---

## Summary

This plan delivers a **self-learning knowledge graph** in ~4 weeks, with:
- ✅ Semantic chunking + embeddings
- ✅ Learnable weight function via spike-timing plasticity
- ✅ Two retrieval channels (fresh + persistent)
- ✅ MCP server for integration
- ✅ SGD training on-the-fly

**MVP**: Get core retrieval + training loop working. Later phases can optimize and integrate deeper into Melode's system.
