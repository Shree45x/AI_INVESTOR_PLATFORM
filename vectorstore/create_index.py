from services.embedding_service import build_embedding_service
from vectorstore.chroma_vector_store import ChromaVectorStore


def create_index():

    # Initialize embedding model
    embeddings = build_embedding_service()

    # Initialize ChromaDB collection
    vector_store = ChromaVectorStore(
        embeddings=embeddings,
        persist_directory="data/chroma_db"
    )

    print("Financial document collection is ready.")

    return vector_store


if __name__ == "__main__":
    create_index()
