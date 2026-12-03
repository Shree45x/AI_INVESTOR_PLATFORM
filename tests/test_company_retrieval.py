
from services.embedding_service import build_embedding_service
from vectorstore.chroma_vector_store import ChromaVectorStore, Retriever


def main():

    embeddings = build_embedding_service()

    vector_store = ChromaVectorStore(embeddings)
    retriever = Retriever(vector_store.client)

    test_cases = [
        ("Apple", "What was Apple's revenue in 2024?"),
        ("Microsoft", "What was Microsoft's revenue in 2024?"),
        ("Tesla", "What was Tesla's revenue in 2024?")
    ]

    for company, query in test_cases:

        print("\n================================")
        print("COMPANY:", company)
        print("QUERY:", query)
        print("================================")

        results = retriever.invoke(
            query=query,
            company=company,
            year=2024,
            top_k=5
        )

        print("Results found:", len(results))

        for index, document in enumerate(results, start=1):

            metadata = document.metadata

            print(f"\nResult {index}")
            print("Company:", metadata.get("company"))
            print("Year:", metadata.get("year"))
            print("Section:", metadata.get("section"))
            print("Content:", document.page_content[:300])

            assert metadata.get("company") == company
            assert str(metadata.get("year")) == "2024"

        assert len(results) > 0, f"No results found for {company}"

        print(f"\n{company}: COMPANY FILTER PASSED")

    print("\nALL COMPANY FILTER TESTS PASSED!")


if __name__ == "__main__":
    main()
