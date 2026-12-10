"""Persistent BM25 index, optional dense vectors, and query caching."""
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any
from functools import lru_cache
from nltk.stem import PorterStemmer
import bm25s
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm import tqdm

from src.chunking import chunk_file
from src.models import MinimalSource

SCHEMA = 5
LEXICAL_FILES = (
    "data.csc.index.npy", "indices.csc.index.npy", "indptr.csc.index.npy",
    "vocab.index.json", "params.index.json",
)
STOP_WORDS = set(ENGLISH_STOP_WORDS) | {
    "vllm", "method", "function", "class", "used", "use", "using",
    "provide", "provides",
}
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


_STEMMER = PorterStemmer()


@lru_cache(maxsize=200000)
def normalize_term(word: str) -> str:
    """Stem alphabetic terms; preserve identifiers with symbols or digits."""
    if word.isalpha():
        return str(_STEMMER.stem(word))
    return word


def tokens(text: str) -> list[str]:
    """Extract identifiers and normalized terms for lexical matching."""
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    whole = re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", text.lower())
    parts = re.findall(
        r"[a-zA-Z][a-zA-Z0-9]*",
        split.replace("_", " ").lower(),
    )
    return [
        normalize_term(word)
        for word in whole + parts
        if word not in STOP_WORDS and len(word) > 1
    ]


def digest(text: str) -> str:
    """Identify content without depending on modification timestamps."""
    return hashlib.sha256(text.encode()).hexdigest()


def load_json(path: Path) -> Any:
    """Load UTF-8 JSON with deterministic error propagation."""
    return json.loads(path.read_text(encoding="utf-8"))


def save_json(path: Path, value: Any) -> None:
    """Atomically replace a JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")
    temporary.replace(path)


class Index:
    """In-memory search engine backed by portable JSON/NumPy artifacts."""

    def __init__(self, directory: str = "data/processed") -> None:
        """Open a generated index; never unpickle untrusted artifacts."""
        self.directory = Path(directory)
        self.payload = load_json(self.directory / "index.json")
        if self.payload["schema"] != SCHEMA:
            raise ValueError("index schema changed; rebuild the index")
        self.chunks = self.payload["chunks"]
        self.bm25 = bm25s.BM25.load(
            str(self.directory / "bm25"), allow_pickle=False)
        self.dense: Any = None
        dense_path = self.directory / "dense.npz"
        if self.payload.get("semantic") and dense_path.exists():
            self.dense = np.load(dense_path)["vectors"]
        self.encoder: Any = None
        self.cache_path = self.directory / "queries.sqlite3"
        with sqlite3.connect(self.cache_path) as db:
            db.execute("CREATE TABLE IF NOT EXISTS queries "
                       "(key TEXT PRIMARY KEY, value TEXT NOT NULL)")

    @staticmethod
    def search_text(chunk: dict[str, Any]) -> str:
        """Include path context alongside original chunk contents."""
        return (str(chunk["source"]["file_path"]) + "\n") * 3 + str(chunk["text"])

    @classmethod
    def build(cls, raw: str = "data/raw", directory: str = "data/processed",
              max_chunk_size: int = 2000, semantic: bool = False,
              incremental: bool = True,
              embedding_model: str = EMBEDDING_MODEL) -> dict[str, Any]:
        """Build the index, reusing unchanged chunks and vectors."""
        started = time.monotonic()
        input_dir, output_dir = Path(raw), Path(directory)
        metadata_path = output_dir / "index.json"

        if not 1 <= max_chunk_size <= 2000:
            raise ValueError("max_chunk_size must be between 1 and 2000")
        if not input_dir.is_dir():
            raise ValueError(f"corpus directory does not exist: {raw}")

        files = sorted(
            path for path in input_dir.rglob("*")
            if path.is_file() and not path.is_symlink()
            and path.suffix.lower() in {".py", ".md", ".rst", ".txt"}
        )

        # Load compatible chunks from the previous build.
        old_index: dict[str, Any] = {}
        if incremental and metadata_path.exists():
            old_index = load_json(metadata_path)

        compatible = (
            old_index.get("schema") == SCHEMA
            and old_index.get("max_chunk_size") == max_chunk_size
        )
        old_chunks: dict[str, list[dict[str, Any]]] = {}
        if compatible:
            for chunk in old_index["chunks"]:
                path = chunk["source"]["file_path"]
                old_chunks.setdefault(path, []).append(chunk)

        # Read files and create or reuse their chunks.
        chunks: list[dict[str, Any]] = []
        file_hashes: dict[str, str] = {}
        changed_files = 0

        for path in tqdm(files, desc="Indexing", unit="file"):
            filename = path.as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            file_hash = digest(text)
            file_hashes[filename] = file_hash

            if compatible and old_index["hashes"].get(filename) == file_hash:
                chunks.extend(old_chunks.get(filename, []))
                continue

            changed_files += 1
            for source in chunk_file(filename, text, max_chunk_size):
                start = source.first_character_index
                end = source.last_character_index
                chunks.append({
                    "source": source.model_dump(),
                    "text": text[start:end],
                })

        if not chunks:
            raise ValueError("corpus contains no nonempty supported text files")

        # Reuse the complete index when its contents and settings match.
        revision = digest(json.dumps(
            [SCHEMA, file_hashes, max_chunk_size, semantic, embedding_model],
            sort_keys=True,
        ))
        required_files = [
            output_dir / "bm25" / name for name in LEXICAL_FILES
        ]
        if semantic:
            required_files.append(output_dir / "dense.npz")

        if (compatible and revision == old_index.get("revision")
                and all(path.is_file() for path in required_files)):
            return {
                "files": len(files), "chunks": len(chunks),
                "changed_files": 0, "reused": True,
                "seconds": round(time.monotonic() - started, 3),
            }

        # Build and save the requested search representations.
        output_dir.mkdir(parents=True, exist_ok=True)
        searchable_texts = [cls.search_text(chunk) for chunk in chunks]

        if semantic:
            cls._save_semantic_vectors(
                searchable_texts, old_index, output_dir, embedding_model,
            )

        corpus_tokens = [tokens(text) for text in searchable_texts]
        if not any(corpus_tokens):
            raise ValueError("corpus contains no searchable tokens")

        bm25_index = bm25s.BM25(k1=1.5, b=0.75, method="lucene")
        bm25_index.index(corpus_tokens, show_progress=True)
        bm25_index.save(str(output_dir / "bm25"), allow_pickle=False)

        save_json(metadata_path, {
            "schema": SCHEMA,
            "revision": revision,
            "hashes": file_hashes,
            "max_chunk_size": max_chunk_size,
            "semantic": semantic,
            "embedding_model": embedding_model,
            "chunks": chunks,
        })
        return {
            "files": len(files), "chunks": len(chunks),
            "changed_files": changed_files, "reused": False,
            "seconds": round(time.monotonic() - started, 3),
        }

    @classmethod
    def _save_semantic_vectors(
        cls,
        searchable_texts: list[str],
        previous_index: dict[str, Any],
        output_directory: Path,
        embedding_model: str,
    ) -> None:
        """Reuse existing vectors and encode only missing text."""
        vectors_path = output_directory / "dense.npz"
        vectors_by_hash: dict[str, Any] = {}

        # Load reusable vectors from the previous index.
        can_reuse_vectors = (
            previous_index.get("semantic")
            and previous_index.get("embedding_model") == embedding_model
            and vectors_path.exists()
        )

        if can_reuse_vectors:
            with np.load(vectors_path) as saved:
                previous_vectors = saved["vectors"]

            for chunk, vector in zip(
                previous_index["chunks"],
                previous_vectors,
            ):
                text_hash = digest(cls.search_text(chunk))
                vectors_by_hash[text_hash] = vector

        # Collect missing text once, even if several chunks contain it.
        text_hashes = [digest(text) for text in searchable_texts]
        missing_texts: dict[str, str] = {}

        for text_hash, text in zip(text_hashes, searchable_texts):
            if text_hash not in vectors_by_hash:
                missing_texts.setdefault(text_hash, text)

        # Load the model only when new vectors are needed.
        if missing_texts:
            import torch
            from sentence_transformers import SentenceTransformer

            torch.set_num_threads(min(4, torch.get_num_threads()))
            encoder = SentenceTransformer(embedding_model, device="cpu")

            new_vectors = encoder.encode(
                list(missing_texts.values()),
                normalize_embeddings=True,
                show_progress_bar=True,
                batch_size=64,
            )

            for text_hash, vector in zip(missing_texts, new_vectors):
                vectors_by_hash[text_hash] = vector

        # Keep vectors in exactly the same order as the current chunks.
        vectors = np.stack([
            vectors_by_hash[text_hash]
            for text_hash in text_hashes
        ])

        temporary_path = output_directory / "dense.tmp.npz"
        np.savez_compressed(temporary_path, vectors=vectors)
        temporary_path.replace(vectors_path)

    def search(self, query: str, k: int = 5,
               mode: str = "lexical") -> list[MinimalSource]:
        """Rank sources using BM25, dense cosine, or reciprocal rank fusion."""
        if k < 0:
            raise ValueError("k must be nonnegative")
        if mode not in {"lexical", "semantic", "hybrid"}:
            raise ValueError("mode must be lexical, semantic, or hybrid")
        if not query.strip() or k == 0:
            return []
        k = min(k, len(self.chunks))
        key = digest(json.dumps([self.payload["revision"], query, k, mode]))
        with sqlite3.connect(self.cache_path) as db:
            hit = db.execute("SELECT value FROM queries WHERE key=?", (key,)).fetchone()
        if hit:
            return [MinimalSource.model_validate(s) for s in json.loads(hit[0])]
        query_tokens = tokens(query)
        lexical = (self.bm25.get_scores(query_tokens) if query_tokens
                   else np.zeros(len(self.chunks), dtype=np.float32))
        scores = lexical
        if mode != "lexical":
            if self.dense is None:
                raise ValueError("semantic index missing; run index --semantic=True")
            if self.encoder is None:
                import torch
                from sentence_transformers import SentenceTransformer
                torch.set_num_threads(min(4, torch.get_num_threads()))
                self.encoder = SentenceTransformer(
                    self.payload["embedding_model"], device="cpu")
            vector = self.encoder.encode([query], normalize_embeddings=True)[0]
            dense_scores = self.dense @ vector
            scores = dense_scores
            if mode == "hybrid":
                scores = np.zeros(len(self.chunks))
                for component in (lexical, dense_scores):
                    ranking = np.argsort(-component, kind="stable")
                    ranking = ranking[component[ranking] > 0][:100]
                    for rank, idx in enumerate(ranking):
                        scores[idx] += 1.0 / (60 + rank + 1)
        ranked = np.argsort(-scores, kind="stable")
        result = [MinimalSource.model_validate(self.chunks[int(i)]["source"])
                  for i in ranked[:k] if scores[i] > 0]
        with sqlite3.connect(self.cache_path) as db:
            db.execute("INSERT OR REPLACE INTO queries VALUES (?, ?)",
                       (key, json.dumps([s.model_dump() for s in result])))
        return result
