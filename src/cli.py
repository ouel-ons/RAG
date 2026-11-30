"""Python Fire CLI and reusable pipeline orchestration."""
from pathlib import Path
from typing import Any

from tqdm import tqdm

from src.evaluation import evaluate
from src.generation import DEFAULT_MODEL, Generator
from src.index import EMBEDDING_MODEL, Index, load_json, save_json
from src.models import (MinimalAnswer, MinimalSearchResults, RagDataset,
                        StudentSearchResults, StudentSearchResultsAndAnswer)


class Pipeline:
    """Index, retrieve, answer, evaluate, and serve a code corpus."""

    def __init__(self, index_directory: str = "data/processed") -> None:
        """Store the index directory; load the index only when needed."""
        self.index_directory = index_directory
        self._index_loaded: Index | None = None

    def engine(self) -> Index:
        """Load the index once and reuse it for subsequent searches."""
        if self._index_loaded is None:
            self._index_loaded = Index(self.index_directory)
        return self._index_loaded

    def index(self, raw_directory: str = "data/raw", max_chunk_size: int = 2000,
              semantic: bool = False, incremental: bool = True,
              embedding_model: str = EMBEDDING_MODEL) -> dict[str, Any]:
        """Build the BM25 index and optionally generate semantic embeddings."""
        result = Index.build(raw_directory, self.index_directory, max_chunk_size,
                             semantic, incremental, embedding_model)
        self._index_loaded = None
        return result

    def search(self, query: str, k: int = 5, mode: str = "lexical",
               save_path: str = "data/output/search.json") -> dict[str, Any]:
        """Retrieve a single question and save subject-compatible JSON."""
        row = MinimalSearchResults(question=query,
                                   retrieved_sources=self.engine().search(
                                       query, k, mode))
        result = StudentSearchResults(search_results=[row], k=k)
        save_json(Path(save_path), result.model_dump())
        return result.model_dump()

    def search_dataset(self, dataset_path: str, k: int = 5,
                       save_directory: str = "data/output/search_results",
                       mode: str = "lexical") -> dict[str, Any]:
        """Retrieve every dataset question, preserving IDs and order."""
        if k < 0:
            raise ValueError("k must be nonnegative")
        dataset = RagDataset.model_validate(load_json(Path(dataset_path)))
        rows = [MinimalSearchResults(question_id=q.question_id, question=q.question,
                                     retrieved_sources=self.engine().search(
                                         q.question, k, mode))
                for q in tqdm(dataset.rag_questions, desc="Retrieving")]
        result = StudentSearchResults(search_results=rows, k=k)
        path = Path(save_directory) / Path(dataset_path).name
        save_json(path, result.model_dump())
        return {"saved": str(path), "questions": len(rows), "k": k}

    def answer(self, query: str, k: int = 5, mode: str = "lexical",
               model: str = DEFAULT_MODEL, max_new_tokens: int = 256,
               save_path: str = "data/output/answer.json") -> dict[str, Any]:
        """Retrieve context and generate one grounded Qwen answer."""
        sources = self.engine().search(query, k, mode)
        row = MinimalAnswer(question=query, retrieved_sources=sources,
                            answer=Generator(model, max_new_tokens).answer(
                                query, sources))
        result = StudentSearchResultsAndAnswer(search_results=[row], k=k)
        save_json(Path(save_path), result.model_dump())
        return result.model_dump()

    def answer_dataset(self, student_search_results_path: str,
                       save_directory: str = "data/output/search_results_and_answer",
                       model: str = DEFAULT_MODEL,
                       max_new_tokens: int = 256) -> dict[str, Any]:
        """Generate a batch while loading model weights only once."""
        results = StudentSearchResults.model_validate(
            load_json(Path(student_search_results_path)))
        generator = Generator(model, max_new_tokens)
        rows = [MinimalAnswer(**q.model_dump(),
                              answer=generator.answer(q.question, q.retrieved_sources))
                for q in tqdm(results.search_results, desc="Answering")]
        output = StudentSearchResultsAndAnswer(search_results=rows, k=results.k)
        path = Path(save_directory) / Path(student_search_results_path).name
        save_json(path, output.model_dump())
        return {"saved": str(path), "questions": len(rows)}

    def evaluate(self, student_search_results_path: str,
                 dataset_path: str) -> dict[str, Any]:
        """Calculate recall against reference locations without using moulinette."""
        return evaluate(StudentSearchResults.model_validate(
            load_json(Path(student_search_results_path))),
            RagDataset.model_validate(load_json(Path(dataset_path))))

    def serve(self, host: str = "127.0.0.1", port: int = 8000) -> None:
        """Expose a local HTTP API; localhost is the safe default."""
        import uvicorn
        from src.api import create_app
        uvicorn.run(create_app(self.index_directory), host=host, port=port)
