"""Validated public interchange models from the subject."""
from typing import List
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


class MinimalSource(BaseModel):
    """An exact, half-open character span in a corpus file."""

    file_path: str
    first_character_index: int = Field(ge=0)
    last_character_index: int = Field(ge=0)

    @model_validator(mode="after")
    def ordered(self) -> "MinimalSource":
        """Reject empty, reversed, or oversized source spans."""
        width = self.last_character_index - self.first_character_index
        if not 0 < width <= 2000:
            raise ValueError("source span must contain 1..2000 characters")
        return self


class UnansweredQuestion(BaseModel):
    """A question with a stable identifier."""

    question_id: str = Field(default_factory=lambda: str(uuid4()))
    question: str


class AnsweredQuestion(UnansweredQuestion):
    """A reference answer and its supporting locations."""

    sources: List[MinimalSource]
    answer: str


class RagDataset(BaseModel):
    """Reference or unanswered questions."""

    rag_questions: List[AnsweredQuestion | UnansweredQuestion]


class MinimalSearchResults(UnansweredQuestion):
    """Ranked evidence for one question."""

    retrieved_sources: List[MinimalSource]


class MinimalAnswer(MinimalSearchResults):
    """An answer grounded in ranked evidence."""

    answer: str


class StudentSearchResults(BaseModel):
    """Batch retrieval output."""

    search_results: List[MinimalSearchResults]
    k: int = Field(ge=0)


class StudentSearchResultsAndAnswer(BaseModel):
    """Batch generation output."""

    search_results: List[MinimalAnswer]
    k: int = Field(ge=0)
