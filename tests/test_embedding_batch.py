
from services.embedding_service import build_embedding_service

# Initialize Ollama embedding model
embeddings = build_embedding_service()

# Create sample financial documents
texts = [
    f"Apple financial report revenue and net income analysis {i}"
    for i in range(328)
]

print("Testing batch embedding...")

try:
    vectors = embeddings.embed_documents(texts)

    print("Batch embedding successful!")
    print("Documents:", len(vectors))
    print("Embedding dimension:", len(vectors[0]))

except Exception as error:
    print("Batch embedding failed!")
    print(error)
