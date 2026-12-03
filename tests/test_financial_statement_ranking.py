
from services.embedding_service import build_embedding_service
from vectorstore.chroma_vector_store import ChromaVectorStore
from retrieval.hybrid_retriever import HybridRetriever
from retrieval.financial_statement_ranker import FinancialStatementRanker

from tests.test_all_kpi_hybrid_retrieval import KPI_CONFIG


def main():

    embeddings = build_embedding_service()

    vector_store = ChromaVectorStore(embeddings)

    retriever = HybridRetriever(vector_store)

    ranker = FinancialStatementRanker()

    total_selected = 0

    print("\n========== FILTERED FINANCIAL EVIDENCE ==========")

    for kpi_name, config in KPI_CONFIG.items():

        print("\n" + "=" * 60)
        print("KPI:", kpi_name)
        print("=" * 60)

        # Retrieve candidate chunks.
        results = retriever.retrieve(
            company="Apple",
            year=2024,
            query=config["query"],
            keywords=config["keywords"]
        )

        print("Retrieved chunks:", len(results))

        # Rank and filter the candidates.
        selected_results = ranker.rank(
            documents=results,
            kpi_name=kpi_name,
            min_score=200,
            top_k=3
        )

        print("Selected evidence:", len(selected_results))

        if selected_results:
            total_selected += 1

        for index, item in enumerate(
            selected_results,
            start=1
        ):

            document = item["document"]

            metadata = document["metadata"]

            print(f"\nEvidence {index}")
            print("Score:", item["score"])
            print("Company:", metadata.get("company"))
            print("Year:", metadata.get("year"))
            print("Section:", metadata.get("section"))
            print("Content:")
            print(document["content"][:700])

    print("\n========== FINAL SUMMARY ==========")

    print("Total KPIs:", len(KPI_CONFIG))
    print("KPIs with selected evidence:", total_selected)

    if total_selected == len(KPI_CONFIG):
        print("ALL SIX KPIs HAVE SELECTED EVIDENCE!")
    else:
        print("SOME KPIs HAVE NO SELECTED EVIDENCE.")


if __name__ == "__main__":
    main()
