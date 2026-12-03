
from services.embedding_service import build_embedding_service

from vectorstore.chroma_vector_store import ChromaVectorStore
from retrieval.hybrid_retriever import HybridRetriever

from rag.kpi_extractor_rag import extract_financial_metrics

# Regression targets (USD millions), shared with the parser unit tests.
from tests.test_financial_table_parser import EXPECTED_2024


def main():

    mismatches = []

    embeddings = build_embedding_service()

    vector_store = ChromaVectorStore(
        embeddings=embeddings,
        persist_directory="data/chroma_db",
    )

    retriever = HybridRetriever(vector_store)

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

            evidence = results.pop("KPI Evidence", {})

            print("\nFINAL RESULT")

            for key, value in results.items():
                print(f"{key}: {value}")

            # Compare the six KPIs with the regression targets.
            print("\nCHECK AGAINST EXPECTED VALUES")

            for kpi, expected in EXPECTED_2024[company].items():

                value = results.get(kpi)
                status = evidence.get(kpi, {}).get("status")
                ok = value is not None and int(value) == expected

                if not ok:
                    mismatches.append((company, kpi, value, expected))

                print(
                    f"{'OK  ' if ok else 'FAIL'} {kpi}: {value} "
                    f"(expected {expected}, status {status})"
                )

        except Exception as error:

            print(f"Failed for {company}: {error}")
            mismatches.append((company, "ALL", None, str(error)))

    print("\n" + "=" * 60)

    if mismatches:
        print(f"{len(mismatches)} KPI(s) did not match:")

        for company, kpi, value, expected in mismatches:
            print(f"  {company} {kpi}: got {value}, expected {expected}")

        raise SystemExit(1)

    print("All 18 KPIs match the expected values.")


if __name__ == "__main__":
    main()
