# melode-kg

A self-learning knowledge graph MCP server for agent memory. It ingests markdown documents, learns relationships between concepts via a neural weight function trained with spike-timing dependent plasticity (STDP), and exposes the graph to LLMs as an MCP server.

## How it works

1. **Ingest** — documents are split into chunks (respecting heading structure), embedded via Ollama, and stored in SQLite + a FAISS index.
2. **Learn** — when an agent navigates the graph, sequential accesses produce training signals. A PyTorch MLP learns to predict edge weights from embedding pairs using an STDP-inspired loss.
3. **Retrieve** — on query, semantic search finds candidates, edge cache expands them via learned neighbors, and an optional recency boost surfaces fresh content.
4. **Serve** — five MCP tools let agents query, explore, and add content.

## Setup

Requires Python 3.13 and [Ollama](https://ollama.com) running locally.

```bash
uv venv .venv313 -p python3.13
uv pip install --python .venv313 -e ".[dev]"
```

Pull the required Ollama models:

```bash
ollama pull nomic-embed-text
ollama pull gemma3:4b
```

Copy `config.template.yaml` to `config.yaml` and edit `config.yaml` to set your vault path and preferences, then start:

```bash
KMP_DUPLICATE_LIB_OK=TRUE .venv313/bin/melode-kg config.yaml
```

> `KMP_DUPLICATE_LIB_OK=TRUE` suppresses an OpenMP conflict between `torch` and `faiss-cpu` on macOS. It is set automatically inside the server process.

## MCP tools

| Tool | Description |
|------|-------------|
| `query(prompt, k, fresh, session_id)` | Semantic search — returns a ranked list of node advertisements |
| `view_node(node_id, session_id)` | Full content + neighbor and child advertisements (training signal) |
| `add_document(doc_id, text)` | Ingest a document into the graph |
| `add_note(text, title)` | Quick-add a note or conversation snippet |
| `get_file_path(node_id)` | Resolve a node back to its source file path |

## Vault auto-sync

Point `vault_path` in `config.yaml` at any directory of markdown files. On startup the server scans for new/modified files and ingests them. A `watchdog` observer then monitors for live changes (debounced 2 s).

## Tests

```bash
KMP_DUPLICATE_LIB_OK=TRUE .venv313/bin/pytest tests/ -v
```

## Project structure

```
src/melode_kg/
├── config.py        # Pydantic config
├── db.py            # SQLite schema + CRUD
├── chunker.py       # Markdown-aware chunking + hierarchy
├── embedding.py     # Ollama client + FAISS VectorIndex
├── ingest.py        # Ingestion pipeline
├── weight_model.py  # PyTorch MLP + checkpoint
├── edge_cache.py    # In-memory cache, background DB flush
├── trainer.py       # STDP signal collection + training loop
├── retrieval.py     # Query + node detail + fresh boost
├── watcher.py       # Vault filesystem watcher
├── server.py        # FastMCP tool definitions
└── main.py          # Startup wiring
```

## Config reference

Key fields in `config.yaml`:

| Key | Default | Description |
|-----|---------|-------------|
| `vault_path` | `.` | Directory to watch for markdown files |
| `chunk.max_tokens` | `2048` | Max tokens per chunk |
| `chunk.overlap_tokens` | `256` | Overlap between adjacent chunks |
| `embedding.embed_model` | `nomic-embed-text` | Ollama model for embeddings |
| `embedding.generate_model` | `gemma3:4b` | Ollama model for descriptions |
| `trainer.tau` | `60.0` | STDP time constant (seconds) |
| `trainer.max_delta_t` | `300.0` | Max inter-access gap to generate a signal |
| `retrieval.fresh_halflife_hours` | `24.0` | Half-life for recency boost |
