from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from .rag import RAG
class API:
    def __init__(self)-> None:
        self.app = FastAPI(
            title="RAG against the machine",
            description=("Local HTTP API for querying the index"
                        " and generating answers."),
            version="1.0",
        )
        self.rag = RAG()
        self._setup_cors()
    def _setup_cors(self)->None:
        self.app.add_middleware(
                CORSMiddleware,
                allow_origins=["*"],
                allow_methods=["GET"],
                allow_headers=["*"],
        )
    def _setup_routes(self)->None:
        @self.app.get("/search")
        def get_search(
            question: str = Query(min_length=3),
            k: int = Query(default=5, ge=0)
        ):
            pass
        @self.app.get("/answer")
        def get_search(
            question: str = Query(min_length=3),
            k: int = Query(default=5, ge=0),
        ):
            pass



api = API()
app = api.app