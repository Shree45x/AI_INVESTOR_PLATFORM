from fastapi import Request


def get_retriever(request: Request):
    """Give a route the HybridRetriever that was created once at startup."""
    return request.app.state.retriever


def get_vector_store(request: Request):
    """Give a route the ChromaVectorStore that was created once at startup."""
    return request.app.state.vector_store