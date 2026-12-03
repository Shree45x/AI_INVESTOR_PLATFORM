
from services.embedding_service import build_embedding_service

from vectorstore.chroma_vector_store import (
    ChromaVectorStore,
    Retriever,
)

from rag.kpi_extractor_rag import extract_financial_metrics


def main():

    embeddings = build_embedding_service()

    vector_store = ChromaVectorStore(
        embeddings=embeddings,
        persist_directory="data/chroma_db",
    )

    retriever = Retriever(vector_store.client)

    companies = [
        ("Apple", 2024),
        ("Microsoft", 2024),
        ("Tesla", 2024),
    ]

    for company, year in companies:

        print("\n" + "=" * 60)
        print(f"COMPANY: {company} | YEAR: {year}")
        print("=" * 60)

        try:

            results = extract_financial_metrics(
                retriever=retriever,
                company=company,
                year=year,
            )

            print("\nFINAL RESULT")

            for key, value in results.items():
                print(f"{key}: {value}")

        except Exception as error:

            print(f"Failed for {company}: {error}")


if __name__ == "__main__":
    main()
