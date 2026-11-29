"""Optional local HTTP API with validated input and structured errors."""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.generation import Generator
from src.index import Index
from src.models import MinimalAnswer, MinimalSearchResults


class Query(BaseModel):
    """Bound API resource consumption and select retrieval mode."""

    query: str = Field(max_length=10000)
    k: int = Field(default=5, ge=0, le=100)
    mode: str = "lexical"


def create_app(index_directory: str = "data/processed") -> FastAPI:
    """Create an application sharing loaded index and generation state."""
    app = FastAPI(title="RAG against the machine")
    engine = Index(index_directory)
    generator = Generator()

    @app.get("/health")
    def health() -> dict[str, int | str]:
        """Report loaded index readiness."""
        return {"status": "ok", "chunks": len(engine.chunks)}

    @app.post("/search", response_model=MinimalSearchResults)
    def search(request: Query) -> MinimalSearchResults:
        """Retrieve evidence or return a useful client error."""
        try:
            return MinimalSearchResults(question=request.query,
                                        retrieved_sources=engine.search(
                                            request.query, request.k, request.mode))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/answer", response_model=MinimalAnswer)
    def answer(request: Query) -> MinimalAnswer:
        """Generate from retrieved sources, reporting unavailable models as 503."""
        result = search(request)
        try:
            return MinimalAnswer(**result.model_dump(), answer=generator.answer(
                request.query, result.retrieved_sources))
        except (OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

    return app
