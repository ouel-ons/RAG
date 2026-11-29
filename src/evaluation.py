"""Independent recall@k calculation; never invokes the official grader."""
from typing import Any

from src.models import AnsweredQuestion, MinimalSource, RagDataset, StudentSearchResults


def overlap(a: MinimalSource, b: MinimalSource) -> float:
    """Return character interval intersection over union in the same file."""
    if a.file_path != b.file_path:
        return 0.0
    intersection = max(0, min(a.last_character_index, b.last_character_index)
                       - max(a.first_character_index, b.first_character_index))
    union = max(a.last_character_index, b.last_character_index) - min(
        a.first_character_index, b.first_character_index)
    return intersection / union if union else 0.0


def evaluate(results: StudentSearchResults, dataset: RagDataset) -> dict[str, Any]:
    """Average per-question source recall, excluding references without sources."""
    by_id = {r.question_id: r for r in results.search_results}
    references = [q for q in dataset.rag_questions
                  if isinstance(q, AnsweredQuestion) and q.sources]
    if not references:
        raise ValueError("evaluation needs answered questions with source locations")
    scores = {}
    for k in sorted({1, 3, 5, results.k}):
        recalls = []
        for q in references:
            found = by_id.get(q.question_id)
            candidates = found.retrieved_sources[:k] if found else []
            count = sum(any(overlap(ref, source) >= 0.05 for source in candidates)
                        for ref in q.sources)
            recalls.append(count / len(q.sources))
        scores[f"recall@{k}"] = sum(recalls) / len(recalls)
    return {"questions_evaluated": len(references), **scores}
