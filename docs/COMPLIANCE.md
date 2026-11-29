# Subject v2.0 checklist

| Requirement | Implementation / evidence |
| --- | --- |
| Python >= 3.10, uv, locked dependencies | pyproject.toml, uv.lock |
| Makefile install/run/debug/clean/lint | Makefile |
| flake8, required mypy flags, annotations/docstrings | make lint |
| Python and Markdown/text chunkers | src/chunking.py; offset/coverage tests |
| Configurable chunk size default 2000, no oversized source | CLI and Pydantic span validation |
| Persist index under data/processed | JSON, bm25s NumPy arrays, dense NPZ |
| At least TF-IDF or BM25 | bm25s Lucene BM25; official public recall@5 85% docs / 78.8% code |
| Exact corpus paths and character locations | Original text offsets, no prefix rewriting |
| All six mandatory Fire commands | index/search/search_dataset/answer/answer_dataset/evaluate |
| Pydantic subject models and JSON files | src/models.py, CLI batch/single outputs |
| tqdm long-running operations | file indexing, retrieval, generation, embeddings |
| Graceful empty/bad input behavior | CLI structured errors, regression tests |
| Qwen/Qwen3-0.6B default, bounded grounding prompt | src/generation.py; real model validation pending access |
| Full index <= 5 min; 200 questions <= 90 s | Measurements in VALIDATION.md |
| Docs recall@5 >= 0.80; code >= 0.50 | Official public evaluator results in VALIDATION.md |
| Bonus: CPU semantic index | MiniLM dense cosine; real model validation pending access |
| Bonus: hybrid retrieval | RRF sparse/dense rankings; real model validation pending access |
| Bonus: incremental indexing | File hashes/reused chunks and vectors; edit/deletion tests |
| Bonus: caching | Persisted index, SQLite revision-aware query cache, warm process state |
| Bonus: local HTTP API | FastAPI /health, /search, /answer; HTTP tests |
| English README and required sections | README.md |
| No large generated artifacts in submission | .gitignore excludes data/, caches, model weights |

The pre-existing archive/PDF attachments remain untouched. They were already in the
repository before this implementation; new corpus copies, indices, models, and
outputs are ignored. The project never imports or invokes the moulinette; only
external validation commands do so.
