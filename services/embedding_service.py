
from langchain_ollama import OllamaEmbeddings

def build_embedding_service():
    embeddings = OllamaEmbeddings(
        model="qwen3-embedding:0.6b",
        base_url="http://localhost:11434"
    )

    return embeddings
