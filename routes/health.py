from fastapi import APIRouter, Depends

from database.connection import get_connection
from routes.dependencies import get_vector_store

router = APIRouter(tags=["health"])


@router.get("/health")
def health_check(vector_store=Depends(get_vector_store)):
    """Check that the API, PostgreSQL and ChromaDB are all working."""

    status = {"api": "ok"}

    # PostgreSQL
    try:
        connection = get_connection()
        connection.close()
        status["database"] = "ok"
    except Exception as error:
        status["database"] = f"error: {error}"

    # ChromaDB
    try:
        chunk_count = vector_store.client._collection.count()
        status["vector_store"] = f"ok ({chunk_count} chunks)"
    except Exception as error:
        status["vector_store"] = f"error: {error}"

    return status