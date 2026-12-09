"""Local HTTP API for the RAG system."""

import logging
from json import JSONDecodeError

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware

from .rag import RAG
from .schemas import MinimalAnswer, MinimalSource


class API:
    """Expose the RAG pipeline through HTTP endpoints."""

    def __init__(self) -> None:
        """Initialize the API and its routes."""
        self.app = FastAPI(
            title="RAG against the machine",
            description=(
                "Local HTTP API for querying the index"
                " and generating answers."
            ),
            version="1.0",
        )

        self.rag = RAG()

        self._setup_cors()
        self._setup_routes()

    def _setup_cors(self) -> None:
        """Configure cross-origin resource sharing."""
        self.app.add_middleware(
            CORSMiddleware,
            allow_origins=["*"],
            allow_methods=["GET"],
            allow_headers=["*"],
        )

    @staticmethod
    def _handle_error(err: Exception) -> HTTPException:
        """Convert RAG exceptions into HTTP errors."""
        if isinstance(err, FileNotFoundError):
            return HTTPException(
                status_code=503,
                detail=(
                    "Required file not found. "
                    "Verify the corpus, index and model files. "
                    "Run the index command if needed."
                ),
            )

        if isinstance(err, PermissionError):
            return HTTPException(
                status_code=500,
                detail="Permission denied when accessing a file.",
            )

        if isinstance(err, JSONDecodeError):
            return HTTPException(
                status_code=500,
                detail="Invalid or corrupted JSON file.",
            )

        if isinstance(err, OSError):
            return HTTPException(
                status_code=500,
                detail="A file or system error occurred.",
            )

        if isinstance(err, MemoryError):
            return HTTPException(
                status_code=503,
                detail="Insufficient memory to process the request.",
            )

        logging.getLogger(__name__).exception(
            "Unexpected RAG error"
        )

        return HTTPException(
            status_code=500,
            detail="An unexpected internal error occurred.",
        )

    def _setup_routes(self) -> None:
        """Register the HTTP endpoints."""

        @self.app.get("/")
        def say_hello() -> dict[str, str]:
            return {
                "message": (
                    "Local HTTP API for querying the index"
                    " and generating answers."
                )
            }

        @self.app.get("/search")
        def get_search(
            question: str = Query(min_length=1),
            k: int = Query(default=5, gt=0),
        ) -> list[MinimalSource]:

            if not question.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Question must not be empty.",
                )

            try:
                return self.rag.search_data(question, k)

            except Exception as err:
                raise self._handle_error(err) from err

        @self.app.get("/answer")
        def get_answer(
            question: str = Query(min_length=1),
            k: int = Query(default=5, gt=0),
        ) -> MinimalAnswer:

            if not question.strip():
                raise HTTPException(
                    status_code=400,
                    detail="Question must not be empty.",
                )

            try:
                return self.rag.answer_data(question, k)

            except Exception as err:
                raise self._handle_error(err) from err


api = API()
app = api.app
