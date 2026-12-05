"""
FastAPI application: creates the app, loads shared resources once,
and plugs in the routers.
"""

from contextlib import asynccontextmanager

from fastapi import FastAPI

from services.embedding_service import build_embedding_service
from vectorstore.chroma_vector_store import ChromaVectorStore
from retrieval.hybrid_retriever import HybridRetriever

from routes import health, kpi, search


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Runs ONCE when the server starts (code before `yield`)
    and once when it stops (code after `yield`).
    """

    print("Starting up: connecting to Ollama embeddings and ChromaDB...")

    embeddings = build_embedding_service()
    vector_store = ChromaVectorStore(embeddings=embeddings)

    # Store shared objects on app.state so every request can reuse them
    app.state.embeddings = embeddings
    app.state.vector_store = vector_store
    app.state.retriever = HybridRetriever(vector_store)

    print("Startup complete. Open http://127.0.0.1:8000/docs")

    yield  # the server handles requests while paused here

    print("Shutting down.")


app = FastAPI(
    title="AI-Powered Investor Intelligence Platform",
    description="KPIs, search and Q&A over company annual reports.",
    version="0.1.0",
    lifespan=lifespan,
)

app.include_router(health.router)
app.include_router(kpi.router)
app.include_router(search.router)


"""
Start the API server:   python app.py
"""

import uvicorn

from config import settings


if __name__ == "__main__":
    uvicorn.run(
        "main:app",               # file main.py, variable app
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=settings.API_RELOAD,
    )