from langchain_ollama import OllamaEmbeddings

from config import settings


def build_embedding_service():
    embeddings = OllamaEmbeddings(
        model=settings.OLLAMA_EMBEDDING_MODEL,
        base_url=settings.OLLAMA_BASE_URL,
    )
    return embeddings