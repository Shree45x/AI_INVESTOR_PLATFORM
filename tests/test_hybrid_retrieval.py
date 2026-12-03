
from services.embedding_service import build_embedding_service
from vectorstore.chroma_vector_store import ChromaVectorStore
from retrieval.hybrid_retriever import HybridRetriever


def main():

    embeddings = build_embedding_service()

    vector_store = ChromaVectorStore(embeddings)

    retriever = HybridRetriever(vector_store)

    # Test Apple revenue retrieval
    results = retriever.retrieve(
        company="Apple",
        year=2024,
        query="Apple total net sales revenue 2024",
        keywords=[
            "Total net sales",
            "Total revenue"
        ]
    )

    print("\n========== HYBRID RETRIEVAL ==========")
    print("Company: Apple")
    print("Year: 2024")
    print("Total results:", len(results))

    for index, document in enumerate(results, start=1):

        metadata = document["metadata"]

        print(f"\n--- Result {index} ---")

        print("Company:", metadata.get("company"))
        print("Year:", metadata.get("year"))
        print("Section:", metadata.get("section"))

        print("Content:")
        print(document["content"][:700])

        assert metadata.get("company") == "Apple"
        assert str(metadata.get("year")) == "2024"

    print("\nHYBRID RETRIEVAL TEST PASSED!")


if __name__ == "__main__":
    main()
