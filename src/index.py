"""Persistent BM25 index, optional dense vectors, and query caching."""
import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Any

import bm25s
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
from tqdm import tqdm

from src.chunking import chunk_file
from src.models import MinimalSource

SCHEMA = 4
LEXICAL_FILES = (
    "data.csc.index.npy", "indices.csc.index.npy", "indptr.csc.index.npy",
    "vocab.index.json", "params.index.json",
)
STOP_WORDS = set(ENGLISH_STOP_WORDS) | {
    "vllm", "method", "function", "class", "used", "use", "using",
    "provide", "provides",
}
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def tokens(text: str) -> list[str]:
    """Keep identifiers and split snake/camel case for natural-language queries."""
    split = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", text)
    whole = re.findall(r"[a-zA-Z_][a-zA-Z_0-9]*", text.lower())
    parts = re.findall(r"[a-zA-Z][a-zA-Z0-9]*", split.replace("_", " ").lower())
    return [w for w in whole + parts if w not in STOP_WORDS and len(w) > 1]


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
        """Rechunk only changed files and refit corpus-wide BM25 statistics.

        BM25 IDF values depend on all documents, so a global sparse refit is
        necessary after edits even though unchanged chunks are reused.
        """
        started = time.monotonic()
        if not 1 <= max_chunk_size <= 2000:
            raise ValueError("max_chunk_size must be between 1 and 2000")
        root, dest = Path(raw), Path(directory)
        if not root.is_dir():
            raise ValueError(f"corpus directory does not exist: {raw}")
        files = sorted(p for p in root.rglob("*") if p.is_file()
                       and not p.is_symlink()
                       and p.suffix.lower() in {".py", ".md", ".rst", ".txt"})
        old: dict[str, Any] = {}
        if incremental and (dest / "index.json").exists():
            old = load_json(dest / "index.json")
        compatible = (old.get("schema") == SCHEMA and
                      old.get("max_chunk_size") == max_chunk_size)
        previous: dict[str, list[dict[str, Any]]] = {}
        if compatible:
            for chunk in old["chunks"]:
                previous.setdefault(chunk["source"]["file_path"], []).append(chunk)
        chunks = []
        hashes = {}
        changed = 0
        for path in tqdm(files, desc="Indexing", unit="file"):
            name = path.as_posix()
            text = path.read_text(encoding="utf-8", errors="replace")
            fingerprint = digest(text)
            hashes[name] = fingerprint
            if compatible and old["hashes"].get(name) == fingerprint:
                chunks.extend(previous.get(name, []))
                continue
            changed += 1
            for source in chunk_file(name, text, max_chunk_size):
                chunks.append({"source": source.model_dump(),
                               "text": text[source.first_character_index:
                                            source.last_character_index]})
        if not chunks:
            raise ValueError("corpus contains no nonempty supported text files")
        revision = digest(json.dumps(
            [SCHEMA, hashes, max_chunk_size, semantic, embedding_model],
            sort_keys=True))
        required = [dest / "bm25" / name for name in LEXICAL_FILES]
        if semantic:
            required.append(dest / "dense.npz")
        if (compatible and revision == old.get("revision") and
                all(path.is_file() for path in required)):
            return {"files": len(files), "chunks": len(chunks), "changed_files": 0,
                    "seconds": round(time.monotonic() - started, 3), "reused": True}
        dest.mkdir(parents=True, exist_ok=True)
        if semantic:
            # Reuse vectors for unchanged contents even if their order shifts.
            vectors_by_text: dict[str, Any] = {}
            if (old.get("semantic") and
                    old.get("embedding_model") == embedding_model and
                    (dest / "dense.npz").exists()):
                vectors = np.load(dest / "dense.npz")["vectors"]
                vectors_by_text = {digest(cls.search_text(c)): v
                                   for c, v in zip(old["chunks"], vectors)}
            missing = list(dict.fromkeys(cls.search_text(c) for c in chunks
                           if digest(cls.search_text(c)) not in vectors_by_text))
            if missing:
                import torch
                from sentence_transformers import SentenceTransformer
                torch.set_num_threads(min(4, torch.get_num_threads()))
                encoder = SentenceTransformer(embedding_model, device="cpu")
                encoded = encoder.encode(missing, normalize_embeddings=True,
                                         show_progress_bar=True, batch_size=64)
                vectors_by_text.update({digest(t): v for t, v in zip(missing, encoded)})
            vectors = np.stack([vectors_by_text[digest(cls.search_text(c))]
                                for c in chunks])
            np.savez_compressed(dest / "dense.tmp.npz", vectors=vectors)
            (dest / "dense.tmp.npz").replace(dest / "dense.npz")
        payload = {"schema": SCHEMA, "revision": revision, "hashes": hashes,
                   "max_chunk_size": max_chunk_size, "semantic": semantic,
                   "embedding_model": embedding_model, "chunks": chunks}
        retriever = bm25s.BM25(k1=1.5, b=0.75, method="lucene")
        corpus_tokens = [tokens(cls.search_text(c)) for c in chunks]
        if not any(corpus_tokens):
            raise ValueError("corpus contains no searchable tokens")
        retriever.index(corpus_tokens, show_progress=True)
        retriever.save(str(dest / "bm25"), allow_pickle=False)
        save_json(dest / "index.json", payload)
        return {"files": len(files), "chunks": len(chunks), "changed_files": changed,
                "seconds": round(time.monotonic() - started, 3), "reused": False}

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
