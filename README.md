*This project has been created as part of the 42 curriculum by ouel-ons.*

# RAG against the machine

## Description

A local Retrieval-Augmented Generation (RAG) system that answers questions
about the supplied vLLM 0.10.1 source code and documentation.

The system indexes the corpus, retrieves relevant passages, and supplies
those passages to **Qwen/Qwen3-0.6B** to generate an answer. Source locations
retain their exact file paths and character ranges.

The default retrieval method is **BM25**, implemented through the `bm25s`
library. The project also implements five bonuses:

- CPU semantic retrieval using MiniLM embeddings.
- Hybrid lexical and semantic retrieval.
- Incremental indexing.
- Persistent index and query-result caching.
- A local HTTP API.

vLLM is the **corpus being searched**. It does not need to be installed or
run as an inference server. Answer generation uses Transformers and PyTorch.

## Instructions

### Requirements

- Python 3.10 or later.
- The `uv` project and package manager.
- Several gigabytes of available disk space and sufficient memory for local
  model inference.
- Internet access for dependency installation and initial model downloads.
- The supplied vLLM, public-dataset, and moulinette archives.

A GPU is not required. PyTorch uses the official CPU wheel index.
Dependency versions are recorded in `uv.lock`.

Install `uv` using the
[official installation instructions](https://docs.astral.sh/uv/getting-started/installation/)
if it is not already available.

Run project commands from the repository root.

### Installation on 42 machines: goinfre

On machines with limited home storage, configure goinfre **before installing
the project dependencies**:

```sh
mkdir -p /goinfre/$USER
python3 scripts/setup_goinfre.py
source .goinfre.env
```

For a different campus storage location:

```sh
python3 scripts/setup_goinfre.py --root /sgoinfre/students/$USER
source .goinfre.env
```

The selected personal storage directory must exist.

The setup script installs dependencies into project-specific goinfre storage
and creates links from the checkout:

```text
.venv  → goinfre virtual environment
.cache → goinfre caches and model downloads
data   → goinfre corpus, indices, and outputs
```

It also creates the Git-ignored `.goinfre.env` file, which configures model
caches, package caches, managed Python storage, and temporary files.

**Run `source .goinfre.env` in every new terminal before project commands.**

Existing local data and caches are moved when safe. Conflicting destinations
or links are refused. An existing real `.venv` cannot safely be relocated:
rename it to `.venv.backup`, rerun setup, and remove the backup only after
the new installation works.

Goinfre may be local to a workstation or cleaned according to campus policy.
Keep source code in Git and recreate the environment when necessary.

### Standard installation

For environments with sufficient storage:

```sh
uv sync --frozen
```

Plain `uv sync` is also supported.

### Prepare the supplied data

```sh
uv run python scripts/prepare_data.py
```

This extracts the supplied archives, checks ZIP integrity, validates extraction
paths, and preserves existing files.

Expected working layout:

```text
.
├── src/
├── scripts/
├── pyproject.toml
├── uv.lock
├── Makefile
├── README.md
└── data/
    ├── raw/
    │   └── vllm-0.10.1/
    ├── datasets/
    │   ├── AnsweredQuestions/
    │   └── UnansweredQuestions/
    ├── processed/
    ├── output/
    │   ├── search_results/
    │   └── search_results_and_answer/
    └── tools/
        ├── moulinette-ubuntu
        └── moulinette-fedora
```

`data/raw/` is the searchable corpus. Reference datasets are used only for
evaluation; indexing and retrieval do not consult their answers or labels.

Generated data, indices, outputs, virtual environments, and caches belong in
ignored local storage. Do not commit generated model weights or outputs.

### Build the lexical index

```sh
uv run python -m src index --max_chunk_size 2000
```

Defaults:

- Corpus: `data/raw/`
- Index: `data/processed/`
- Maximum chunk size: 2000 characters.
- Semantic vectors: disabled.
- Incremental indexing: enabled.

### Search one question

```sh
uv run python -m src search \
  "How do I dynamically load a LoRA adapter?" \
  --k 5 \
  --save_path data/output/search.json
```

The command returns up to `k` ranked source locations. Each location contains
a file path and a half-open character range.

### Generate one answer

```sh
uv run python -m src answer \
  "How do I dynamically load a LoRA adapter?" \
  --k 5 \
  --save_path data/output/answer.json
```

The default model is `Qwen/Qwen3-0.6B`.

First use downloads the model. Subsequent runs can use cached files, although
a new process still needs to load the model into memory.

A compatible local model directory or another supported Transformers causal
language model can be selected explicitly:

```sh
uv run python -m src answer \
  "How do I dynamically load a LoRA adapter?" \
  --model /path/to/local/model \
  --k 5
```

The required Qwen model remains the evaluation default. Other models must
provide compatible tokenization, chat formatting, and generation behavior.

### Search a dataset

```sh
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --save_directory data/output/search_results/UnansweredQuestions
```

Repeat with `dataset_code_public.json` for code questions.

Keep outputs from `AnsweredQuestions` and `UnansweredQuestions` in separate
directories: their dataset filenames can be identical.

### Evaluate retrieval

Independent recall calculation:

```sh
uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json
```

Official public evaluation:

```sh
data/tools/moulinette-ubuntu evaluate_student_search_results \
  data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --k 10 --max_context_length 2000
```

Use the appropriate executable for the operating system.

The application does not import or invoke the moulinette. It is an external
evaluation tool.

Private datasets and exam scripts are supplied separately for evaluation.
Private datasets are not expected to be included in the student repository.

### Generate answers for saved search results

```sh
uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

This command uses the saved retrieved sources. It does not repeat retrieval.
The generator reuses its loaded model across questions.

Full answer batches can take a long time on CPU.

### Configure paths

The index directory is a global Fire option placed before the command:

```sh
uv run python -m src --index_directory /tmp/custom-index \
  index --raw_directory data/raw

uv run python -m src --index_directory /tmp/custom-index \
  search "prefix caching" --save_path /tmp/search.json
```

For official evaluation, preserve corpus paths such as:

```text
data/raw/vllm-0.10.1/docs/features/lora.md
```

The evaluator compares file paths exactly. Run from the repository root and
avoid rewriting returned path prefixes.

### Development commands

```sh
make install
make lint
make run ARGS='index'
make run ARGS='search "prefix caching" --k 5'
make debug ARGS='search "prefix caching"'
make clean
```

The Makefile provides the required `install`, `run`, `debug`, `clean`, and
`lint` targets.

`make lint` runs:

```sh
flake8 .
mypy . --warn-return-any --warn-unused-ignores \
  --ignore-missing-imports --disallow-untyped-defs --check-untyped-defs
```

Extracted third-party corpus directories are excluded from project linting.

## System architecture

```text
Raw code and documentation
          ↓
Chunking and source-location tracking
          ↓
Tokenization → BM25 index
          └→ Optional MiniLM embeddings
                         ↓
Question → Retrieval → Ranked source locations
                         ↓
Read passages → Allocate context → Build Qwen prompt
                         ↓
                  Generate answer
                         ↓
          Validated JSON with answer and sources
```

Main components:

| File | Responsibility |
| --- | --- |
| `src/__main__.py` | Fire entry point and controlled command errors |
| `src/cli.py` | Pipeline orchestration and CLI commands |
| `src/models.py` | Pydantic input/output models |
| `src/chunking.py` | Python and documentation chunking |
| `src/index.py` | Index construction, persistence, retrieval, and query caching |
| `src/generation.py` | Prompt preparation and local Qwen generation |
| `src/evaluation.py` | Independent source-based recall calculation |
| `src/api.py` | Local HTTP interface |

Search files follow `StudentSearchResults`; answer files follow
`StudentSearchResultsAndAnswer`. These include question IDs, question text,
retrieved source locations, and, for generation, an answer.

The CLI prints human-readable results or summaries in addition to saving JSON.

## Chunking strategy

Python files are parsed using the built-in AST module. Definition boundaries
for classes, regular functions, async functions, and decorators provide
segmentation points, including nested definitions.

Markdown documentation uses heading boundaries. `.rst` and `.txt` files are
also supported. Sections without useful headings remain searchable through
bounded windows.

Oversized sections are split into overlapping character windows:

```text
overlap = min(200, max_chunk_size // 5)
```

The maximum chunk size defaults to 2000 characters and is configurable from
1 to 2000. Whitespace-only chunks are omitted. Invalid Python syntax falls
back to character-window segmentation without executing the source.

Each chunk retains:

- Its text.
- The exact corpus path.
- Its first character index.
- Its last character index, excluded from the span.

Smaller chunks improve focus but can lose context. Larger chunks preserve
context but can mix topics and consume more generation input space.
Overlap reduces boundary information loss at the cost of duplicated text.

## Retrieval method

### Default lexical retrieval: BM25

The project uses the `bm25s` library with Lucene BM25:

```text
k1 = 1.5
b  = 0.75
```

BM25 rewards informative matching terms, saturates repeated-term contributions,
and normalizes for chunk length relative to the corpus average.

The tokenizer preserves whole identifiers and extracts snake_case/camelCase
components. It removes English stopwords and selected generic code-query
terms. Repeated terms are retained.

Each chunk's searchable text includes its file path three times to provide
module and documentation context.

Retrieval scores chunks, sorts them deterministically, and returns up to `k`
positive-scoring source locations.

### Semantic retrieval

The semantic bonus uses:

```text
sentence-transformers/all-MiniLM-L6-v2
```

It generates normalized 384-dimensional embeddings on CPU. The question is
encoded using the same model. Dot products between normalized vectors produce
cosine similarity scores.

```sh
uv run python -m src index --semantic=True
uv run python -m src search \
  "reuse previously computed tokens" --mode semantic
```

A compatible local Sentence Transformers encoder can be selected:

```sh
uv run python -m src index \
  --semantic=True --embedding_model /path/to/local/encoder
```

### Hybrid retrieval

Hybrid mode combines lexical and semantic rankings using reciprocal rank
fusion, considering up to 100 positive-scoring results from each:

```text
combined score = sum(1 / (60 + rank))
```

Ranks in this expression start at one.

```sh
uv run python -m src search \
  "reuse previously computed tokens" --mode hybrid
```

Hybrid retrieval is not guaranteed to outperform the lexical baseline.

## Answer generation

Generation uses the retrieved source locations to read evidence from the
original corpus.

The implementation:

1. Loads Qwen and its tokenizer when needed.
2. Reserves output space within the configured context budget.
3. Tokenizes the evidence and allocates prompt space across passages.
4. Gives priority to filenames matching question terms, preserving retrieval
   order for ties and original source citation numbers.
5. Applies Qwen's chat template with thinking disabled.
6. Generates on CPU without random sampling.
7. Decodes only the newly generated answer tokens.

The default working context budget is 4096 tokens, including up to 256 output
tokens. The model's configured context limit is also checked.
Oversized questions are truncated to their configured allowance.

Instructions request evidence-grounded answers, exact identifiers, citations,
and abstention when evidence is insufficient. Example values must not be
treated as documented defaults.

These instructions do not guarantee factual correctness. Qwen may omit
prerequisites, fail to cite evidence, or produce incomplete answers. With no
sources or an empty question, the application returns a fixed abstention
without running the model.

## Bonus features

### Incremental indexing

SHA-256 hashes detect file-content changes.

- Unchanged compatible chunks are reused.
- New or edited files are rechunked.
- Deleted files disappear from the next index.
- Compatible embeddings for unchanged searchable text are reused.

Global BM25 statistics are rebuilt after changes because term rarity and
average chunk length depend on the corpus.

```sh
uv run python -m src index
uv run python -m src index --semantic=True
```

To rebuild without reusing the previous index:

```sh
uv run python -m src index --incremental=False
```

### Caching

The system persists index artifacts and reuses the complete index when the
corpus, settings, and required files are unchanged.

SQLite also stores query results in:

```text
data/processed/queries.sqlite3
```

Cache keys include the index revision, query, `k`, and retrieval mode.
The cache stores retrieved source locations, not generated answers.

Loaded indices and models are reused within their running batch/API objects.
Downloaded model files can be reused by subsequent processes.

### Local HTTP API

Start the server:

```sh
uv run python -m src serve --host 127.0.0.1 --port 8000
```

In another terminal:

```sh
curl -sS http://127.0.0.1:8000/health

curl -sS http://127.0.0.1:8000/search \
  -H 'Content-Type: application/json' \
  -d '{"query":"dynamic LoRA adapter","k":3,"mode":"lexical"}'

curl -sS http://127.0.0.1:8000/answer \
  -H 'Content-Type: application/json' \
  -d '{"query":"How do I load a LoRA adapter?","k":3}'
```

Endpoints:

| Endpoint | Purpose |
| --- | --- |
| `GET /health` | Report loaded index readiness |
| `POST /search` | Retrieve source locations |
| `POST /answer` | Retrieve sources and generate an answer |
| `GET /docs` | Automatically generated interactive API documentation |

API requests validate query length and require `0 <= k <= 100`.
Restart the server after externally rebuilding the index.

The API is intended for local use and has no authentication layer.
Keep it bound to loopback unless access control is added.

## Performance analysis

The following public-dataset results were measured with 2000-character
chunks. The supplied moulinette accepted the result files as valid.

| Retrieval mode | Docs recall@5: 100 questions | Code recall@5: 99 questions |
| --- | ---: | ---: |
| BM25 | 85.0% | 78.8% |
| Semantic | 68.0% | 53.5% |
| Hybrid | 85.0% | 75.8% |

The mandatory targets are docs recall@5 >= 80% and code recall@5 >= 50%.
The default BM25 workflow meets both targets on these public datasets.
Private-dataset performance remains unverified.

### Recorded runtime measurements

| Operation | Recorded total command time |
| --- | ---: |
| Fresh lexical indexing: 1969 files, 28006 chunks | Approximately 12.5 seconds |
| Semantic retrieval: 100 docs questions | Approximately 20.8 seconds |
| Semantic retrieval: 99 code questions | Approximately 17.7 seconds |
| Hybrid retrieval: 100 docs questions | Approximately 21 seconds |
| Hybrid retrieval: 99 code questions | Approximately 21 seconds |
| Initial full semantic indexing | Approximately 19 minutes |
| Reuse of unchanged full semantic index | Approximately 1.85 seconds |

These are recorded runs, not timing guarantees. Hardware, load, cache state,
downloads, and the current implementation can affect timings.

The official mandatory evaluation checks full lexical indexing against 300
seconds and retrieval of 200 private questions against 90 seconds. Separate
public dataset timings do not establish the official throughput result.

School staff clarified that semantic and hybrid bonuses are assessed
separately from the mandatory lexical baseline. The slow semantic build is
documented as a bonus performance limitation.

### Experiments and observations

- The earlier TF-IDF implementation obtained 76% docs and 63.6% code recall@5.
  BM25 improved the measured public results and became the default.
- An earlier chunk-size comparison measured 83% docs and 75.8% code recall@5
  with 1000-character chunks, versus 85% and 78.8% with 2000-character chunks.
- Semantic-only retrieval performed worse than BM25 on both public datasets.
- Hybrid retrieval matched BM25 at docs recall@5 but scored lower on code.
- Incremental behavior was demonstrated with temporary-file edits and
  deletions, followed by checks of the retrieved content.
- Index reuse and persistent query-cache entries were demonstrated.
- The HTTP health, search, answer, and invalid-input paths were demonstrated.
- Generation was manually checked on several examples, including dynamic LoRA
  loading and OpenAI-compatible server configuration.

These checks do not replace the official private retrieval run or the
three-question answer assessment. The answer assessment requires at least two
satisfactory answers and permits minor incompleteness.

## Design decisions and trade-offs

- **BM25 as the default:** fast and effective for exact identifiers, but less
  able to match paraphrases with little shared vocabulary.
- **A dedicated BM25 library:** avoids maintaining a custom scoring formula
  while retaining control over preprocessing and chunking.
- **Two chunking strategies:** respect code and documentation structure, with
  character windows enforcing the source-size limit.
- **Path weighting:** supplies contextual terms but may also introduce noise.
- **Exact source locations:** support traceability and evaluator matching;
  corpus edits require reindexing.
- **JSON and numerical arrays:** avoid pickle-based index serialization.
- **Content hashes and revisions:** allow incremental reuse and prevent
  returning query-cache results for an older index.
- **CPU models:** work without a GPU but make first-time semantic indexing
  and answer generation more expensive.
- **Bounded generation context:** controls memory and runtime but can shorten
  evidence or very long questions.
- **Filename-based evidence ordering:** improved a tested server-configuration
  answer but remains a heuristic rather than a learned reranker.
- **A shared CLI/API engine:** avoids duplicating retrieval and generation
  implementations.

## Reliability

The application handles invalid inputs with controlled output or errors rather
than unhandled Python tracebacks.

Demonstrated cases include:

```sh
uv run python -m src search "" --k 10
uv run python -m src search "asdfghjkl" --k 10
uv run python -m src answer "What is vLLM?" --k 0
uv run python -m src search_dataset --dataset_path /nonexistent.json
```

Empty results and nonzero exit codes for invalid files are expected.
Graceful failure does not mean incorrectly reporting an operation as successful.

## Model downloads and cache configuration

The public Qwen and MiniLM models do not require a personal API key.
Their first use requires network access to Hugging Face and its storage
destinations. Once all required files are cached, they can be loaded offline.

Cache locations follow the environment configuration. On 42 machines, source
`.goinfre.env` to direct downloads to goinfre. Without an override, Hugging Face
normally uses its standard user cache.

`HF_HOME` selects Hugging Face's storage root; `HF_HUB_CACHE` can select the
model-repository cache directly.

## Resources

- [Project subject](RAG.pdf)
- [bm25s](https://github.com/xhluca/bm25s)
- [BM25 overview](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Scikit-learn text feature extraction](https://scikit-learn.org/stable/modules/feature_extraction.html#text-feature-extraction)
- [Sentence Transformers](https://www.sbert.net/)
- [MiniLM model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Qwen3-0.6B model card](https://huggingface.co/Qwen/Qwen3-0.6B)
- [Transformers generation](https://huggingface.co/docs/transformers/main_classes/text_generation)
- [Pydantic](https://docs.pydantic.dev/)
- [Python Fire](https://google.github.io/python-fire/)
- [FastAPI](https://fastapi.tiangolo.com/)
- [uv](https://docs.astral.sh/uv/)

### AI usage

Codex assisted with subject analysis, environment preparation, troubleshooting, documentation, and interpretation of public
validation results.
