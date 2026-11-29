*This project has been created as part of the 42 curriculum by ouel-ons.*

# RAG against the machine

## Description

A local Python RAG pipeline for the supplied vLLM 0.10.1 codebase and documentation.
It preserves exact file paths and character offsets, retrieves evidence with BM25,
and asks **Qwen/Qwen3-0.6B** to answer from that evidence. Optional CPU embeddings,
hybrid retrieval, incremental indexing, persistent caches, and an HTTP API implement
the five subject bonuses.

The curriculum login above follows the repository owner; replace it if your 42
login differs. The supplied PDF is the authoritative specification.

## Instructions

Requires Python 3.10+, `uv`, and several GB of free disk space. No GPU or vLLM
installation is required: vLLM is the **input corpus**, not the inference backend.
PyTorch is installed from its official CPU wheel index. Dependency versions are
recorded in `uv.lock`; `uv sync` is sufficient to install them.

```sh
uv sync --frozen
uv run python scripts/prepare_data.py
uv run python -m src index --max_chunk_size 2000
uv run python -m src search "How do I load a LoRA adapter?" --k 5
uv run python -m src answer "How do I load a LoRA adapter?" --k 5
```

### 42 machines: put dependencies and models in goinfre

From the repository root, run this once (no sudo):

```sh
mkdir -p /goinfre/$USER
python3 scripts/setup_goinfre.py
source .goinfre.env
uv run python scripts/prepare_data.py
uv run python -m src index
uv run python -m src search "How does prefix caching work?" --k 5
```

The default storage root is `/goinfre/$USER`. If your campus uses a different
personal storage directory, create it first and pass its actual path:

```sh
python3 scripts/setup_goinfre.py --root /sgoinfre/students/$USER
```

The script installs locked dependencies in a goinfre virtual environment and links
`.venv`, `.cache`, and `data` from the checkout to isolated storage for this clone.
That includes PyTorch, uv caches/managed Python, Hugging Face model weights,
Sentence Transformers/Torch caches, extracted corpus, indices, and outputs. Existing
local data and caches are moved intact; conflicting destinations are refused.
An existing real `.venv` must first be renamed to `.venv.backup`, because virtual
environments cannot safely be moved. Remove that backup only after the new setup
works. Existing links to other locations are preserved and reported as conflicts.

**In every new terminal**, run `source .goinfre.env` from the repository root before
`uv sync`, `uv run`, or `make`. The file is local and ignored by Git; no shell
profile is modified. Plain `uv sync` still finds the linked `.venv`, but sourcing
also directs managed Python, temporary files, and tool/model caches to goinfre.
Keep running from the checkout root: the `data` link preserves the exact relative
paths expected by the evaluator.

If `uv` is missing, install its CLI into your personal goinfre directory using the
[official standalone installer](https://docs.astral.sh/uv/getting-started/installation/):

```sh
mkdir -p /goinfre/$USER/bin /goinfre/$USER/tmp
curl -LsSf https://astral.sh/uv/install.sh -o /goinfre/$USER/tmp/uv-install.sh
UV_INSTALL_DIR=/goinfre/$USER/bin UV_NO_MODIFY_PATH=1 \
  sh /goinfre/$USER/tmp/uv-install.sh
export PATH="/goinfre/$USER/bin:$PATH"
```

Adapt these paths if your campus uses another mount. The model downloads require
Internet access even when their destination is goinfre. Storage can be local to
the workstation and may be cleaned by the school: check campus policy, keep source
code in Git, and rerun setup after changing machines. Do not share one virtual
environment between different machines or Python installations. To undo the setup,
unlink the checkout's three links and remove `.goinfre.env`; the storage remains
intact until you explicitly remove it.

The preparation script checks ZIP CRCs, prevents path traversal, preserves existing
files, and puts corpus/datasets/tools in ignored `data/` directories. Run from the
repository root to retain the exact `data/raw/vllm-0.10.1/...` paths required by the
grader. Character offsets use Python Unicode string indices and half-open spans.

```sh
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 --save_directory data/output/search_results/UnansweredQuestions

# Independent implementation of recall@k, useful during iteration:
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# Official evaluator (only you invoke it; the solution never calls it):
data/tools/moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Repeat with `dataset_code_public.json` for code questions. Keep AnsweredQuestions
and UnansweredQuestions outputs in separate directories to avoid collisions.
`index_directory` is a global Fire option before the command; all other paths are
command options, for example:

```sh
uv run python -m src --index_directory /tmp/my-index index --raw_directory data/raw
uv run python -m src --index_directory /tmp/my-index search "prefix caching" \
  --save_path /tmp/search.json
```

Every search/answer command writes JSON validated by the subject's Pydantic
models. Single-query commands additionally print their result; batch commands
report the output path. `k=0` and blank queries return no evidence. Negative `k`,
malformed files, unavailable models, and missing indices produce a concise error
and nonzero exit status without an unhandled traceback.

### Updating from the earlier custom BM25 implementation

```sh
git pull origin main
source .goinfre.env  # on 42 machines configured for goinfre
uv sync --frozen
# Keep your existing semantic vectors while rebuilding the lexical index:
uv run python -m src index --semantic=True
```

If you have never built semantic vectors, run plain `index` instead. The new index
schema invalidates old query caches. Existing compatible dense vectors are reused
without loading the embedding model; only new or changed chunk texts are encoded.

### Bonus commands

```sh
# Enable CPU semantic vectors; the default lexical workflow stays available.
uv run python -m src index --semantic=True
# Optional offline/local encoder: index --semantic=True --embedding_model /path/to/model
uv run python -m src search "reuse previously computed tokens" --mode semantic
uv run python -m src search "reuse previously computed tokens" --mode hybrid

# Incremental by default: hashes detect edits, additions, and deletions.
uv run python -m src index --semantic=True
# Force a fresh rebuild:
uv run python -m src index --incremental=False

# Local API (run in a separate terminal):
uv run python -m src serve --host 127.0.0.1 --port 8000
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"dynamic LoRA adapter", "k":5, "mode":"lexical"}'
```

Restart the API after rebuilding the index so it loads the new artifacts.
`POST /answer` accepts the same request and generates with Qwen; `/docs` exposes
OpenAPI documentation. API `k` is limited to 100. The API is local and unauthenticated;
keep it bound to loopback unless you add access control yourself.

First model use downloads `Qwen/Qwen3-0.6B` or
`sentence-transformers/all-MiniLM-L6-v2`. Allow HTTPS to Hugging Face and its model
storage/CDN domains in restricted environments. No account or API key is required
for these public models. Downloads retain TLS and artifact verification. Cached
models work offline. `HF_HOME` can select a shared model cache; the default is
`.cache/huggingface` in the working directory. `--model` can select another
compatible local directory/model; the required default remains Qwen.

### Development

```sh
make install
make test
make lint
make run ARGS='search "prefix caching" --k 5'
make debug ARGS='search "prefix caching"'
make clean
```

`make lint` executes the subject's flake8 and mypy flags. Extracted third-party
corpus code is excluded: it is searchable data, not this project's implementation.
Tests use temporary corpora so indexing tests cannot pollute your working index.
See [validation](docs/VALIDATION.md) for measured results and outstanding checks.

## System architecture

1. `src/chunking.py` splits Python at AST definition/decorator boundaries and
   Markdown/text at headings. Oversized sections use overlapping character windows.
2. `src/index.py` adds path context, tokenizes whole identifiers and snake/camel
   components, builds sparse BM25 weights, and persists JSON/NumPy artifacts.
3. Retrieval sums BM25 term scores. Optional MiniLM embeddings provide
   dense cosine similarity; hybrid mode applies reciprocal rank fusion (RRF).
4. `src/generation.py` packs ranked evidence into a bounded chat prompt, disables
   Qwen thinking, and generates deterministically on CPU with source citations.
5. `src/models.py` validates JSON boundaries; CLI and API orchestrate the same engine.
6. `src/evaluation.py` computes per-question source recall with path equality and
   character-span IoU >= 0.05, independently of the official evaluator.

## Chunking strategy

Python gets definition-aware segmentation, including nested functions/methods.
Invalid Python falls back to bounded character windows without executing code.
Markdown uses heading sections. Windows overlap by up to 200 characters (20% for
small limits); whitespace-only chunks are omitted. No source can exceed 2000
characters. `--max_chunk_size` supports 1..2000, default 2000. Original text is
retained in the index and never normalized before calculating source offsets.

## Retrieval method

The mandatory lexical method uses the **bm25s** library
(Lucene BM25, k1=1.5, b=0.75); the project does not implement its own scoring formula. Whole identifiers
plus camel/snake components connect natural language to code; English stopwords
and generic code-query words are removed. Path text is included three times to
supply module/document context. Saturated term frequency and document-length
normalization rank chunks deterministically. Nonsensical out-of-vocabulary queries produce no matches.
Semantic mode uses normalized 384-dimensional MiniLM embeddings. Hybrid mode
combines the top 100 lexical and dense ranks with RRF constant 60. No reference
answers, question IDs, or evaluation labels are used during indexing or retrieval.

## Design decisions and challenges

- Portable JSON and NumPy arrays avoid unsafe pickle deserialization. Loaded indices
  and models are reused within a batch/API process.
- File SHA-256 hashes detect content changes even when timestamps are unchanged.
  Only changed files are rechunked; deleted files disappear. BM25 statistics must
  be refitted globally because IDF depends on the corpus. Semantic vectors for
  unchanged chunk contents are reused.
- SQLite query caching includes the corpus revision, query, `k`, and mode, so old
  results cannot be returned after a corpus change.
- Generation reserves output tokens and prompt overhead before truncating evidence.
  A small CPU model may still give incomplete answers; explicit abstention and
  evidence citations reduce unsupported claims but do not guarantee correctness.
- The supplied corpus contains its own tests. Test discovery is restricted to this
  project's `tests/`, preventing accidental execution of GPU-dependent vLLM tests.
- Runtime caches live in writable local directories for cloud sandbox compatibility.

## Performance analysis

Public official recall@5 is **85% docs** and **78.8% code** with 2000-character
chunks. See [docs/VALIDATION.md](docs/VALIDATION.md) for measured timings and recall,
including the subject's docs >= 80% and code >= 50% recall@5 targets. A passing
unit test or an evaluator self-check is not evidence of retrieval quality.
The subject also requires full indexing <= 5 minutes and 200 queries <= 90 seconds;
these must be measured on the target machine. Semantic indexing includes CPU model
encoding and may take longer than lexical indexing, especially on first download.

## Resources

- [Subject and required interface](RAG.pdf)
- [Text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [bm25s library](https://github.com/xhluca/bm25s)
- [BM25 overview](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Sentence Transformers](https://www.sbert.net/)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Transformers generation](https://huggingface.co/docs/transformers/main_classes/text_generation)
- [Pydantic](https://docs.pydantic.dev/), [Python Fire](https://google.github.io/python-fire/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [Development log](docs/DEVELOPMENT.md) and [requirements checklist](docs/COMPLIANCE.md)

AI usage: Codex assisted with reading the subject, environment preparation, pipeline
implementation, tests, documentation, and analysis of public validation results.
Review and understand the implementation and measured limitations before defense;
no hidden dataset is used and no grade is guaranteed.
