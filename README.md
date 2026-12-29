# DR_AIJSONA (Rust)

Rust port of DR_AIJSONA, the policy-aware question-answering service over JSON records. It has the same endpoints, the same access rules and the same schema and policy format as the Python version. Some components are different, and they are listed below.

## Run

Requires Rust 1.85+ and a running Ollama server with an embedding model and a chat model.

```bash
# create .env in the project root, as shown below
cargo run --release
```

```env
OLLAMA_BASE_URL=http://localhost:11434
OLLAMAMODEL=llama3
OLLAMAEMBEDMODEL=nomic-embed-text
JWT_SECRET=your_erp_jwt_signing_key
DATA_PATH=./data
SCHEMA_PATH=./schemas
POLICY_FILE=./policy.json
FAISS_BASE_PATH=./faiss_index        # index generations (name kept for compatibility)
SEMANTIC_CACHE_PATH=./semantic_cache_data
RETRIEVAL_K=10
CONTEXT_TOP_N=3
SEMANTIC_THRESHOLD=0.98              # cosine similarity
EXACT_CACHE_TTL=1200
BIND_ADDR=0.0.0.0:8000
```

## Endpoints

| Method | Path | Auth | Notes |
|--------|------|------|-------|
| POST | `/ask` | any role | `{"question": "..."}` returns `{"answer", "source"}` |
| POST | `/retrain` | admin | Builds a new index generation in the background |
| GET | `/health` | none | `semantic_cache_loaded` is true once a store is loaded |

Auth is a Bearer JWT (HS256, signed with `JWT_SECRET`) with a `role` claim. `exp` is checked when present.

## Behaviour (same as the fixed Python version)

- Fields are visible only when the role holds their `policy`.
- `/retrain` re-reads data, schemas and `policy.json`, and switches to the new generation only after every role is built.
- Caches are keyed by generation and role. A semantic answer is reused only when role, generation and entity words match.
- Relations merge the related record's visible fields as `<key>__<field>`, with a circular-reference guard.

## Differences from the Python version

| Area | Python | Rust |
|------|--------|------|
| Vector search | FAISS (approximate options available) | Brute-force cosine in `src/vector.rs`. Exact, but about 0.19 s per query over 200k × 768 vectors |
| Re-ranking | FlashRank cross-encoder | Lexical token overlap in `src/rerank.rs`. Weaker for paraphrased questions |
| Semantic cache vector | Embedding of the **answer** text | Embedding of the **question** (fixes a matching flaw in the Python version) |
| Exact cache persistence | diskcache, survives restarts | In memory, cleared on restart |
| Semantic threshold | FAISS relevance score | Cosine similarity |
| Python `str()` on lists/dicts | Python repr | JSON text (differs only in quoting) |

## Performance (release build, generated data)

| Invoices | Documents | `load_documents` |
|---------:|----------:|-----------------:|
| 2,000 | 2,550 | 0.03 s |
| 16,000 | 20,400 | 0.21 s |
| 200,000 | 255,000 | 2.76 s |

Vector search is brute force, so it grows linearly with the number of documents. For more than about a million documents, replace `VectorStore` with an approximate index (HNSW) behind the same `search` API.

## Tests

```bash
cargo test
```

The integration tests in `tests/behaviour.rs` port the Python suite. They use a fake embedder and fake LLM, so they check access rules, caching and retrain behaviour, not answer quality. The fixtures in `tests/fixtures` are the sample dataset.

A smoke test against a real HTTP server (a stand-in for Ollama) was run as part of this port. It confirmed the endpoints, the 401/403 responses and the role-filtered context.

## Layout

```
src/
  main.rs      entry point
  lib.rs       module list
  api.rs       endpoints, auth, RAG chain
  brain.rs     index generations, per-role retrievers, entity signatures
  loader.rs    policy-aware loader and relation resolver
  vector.rs    cosine vector store with persistence
  semantic.rs  semantic cache with file locking
  cache.rs     exact cache with TTL
  embed.rs     Ollama client (Embedder and Llm traits)
  rerank.rs    lexical re-ranker
  config.rs    environment configuration
tests/         behaviour tests and fixtures
examples/bench.rs  scale benchmark
```
