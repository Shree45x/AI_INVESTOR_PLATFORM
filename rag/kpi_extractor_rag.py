
from typing import Optional

from langchain_core.documents import Document
from pydantic import BaseModel, ConfigDict, Field

from llm.ollama_llm import get_structured_completion

# Numerical KPIs are read by the deterministic table parser.
# The LLM is used only for narrative fields (risks, growth drivers).
from ingestion.financial_table_parser import (
    KPI_DEFINITIONS,
    STATUS_VERIFIED,
    extract_kpi_value,
)


# =========================================================
# 1. KPI CONFIGURATION
# =========================================================

# Row-label aliases and statement types live in
# ingestion/financial_table_parser.py (KPI_DEFINITIONS), so the parser
# and the retriever always use the same definitions. Only the search
# query is defined here.
KPI_SEARCH_QUERIES = {
    "Revenue": "total revenue net sales",
    "Net Income": "net income net earnings",
    "Operating Income": "operating income income from operations",
    "Cash Flow from Operating Activities": "operating cash flow",
    "Total Assets": "total assets",
    "Total Liabilities": "total liabilities",
}

KPI_CONFIG = {
    kpi_name: {
        "aliases": definition["aliases"],
        "query": KPI_SEARCH_QUERIES[kpi_name],
        "statement": definition["statement"],
    }
    for kpi_name, definition in KPI_DEFINITIONS.items()
}


# =========================================================
# 2. STRUCTURED OUTPUT FOR RISK FACTORS AND GROWTH DRIVERS
# =========================================================

class FinancialNarrative(BaseModel):

    model_config = ConfigDict(populate_by_name=True)

    risk_factors: Optional[list[str]] = Field(
        default=None,
        alias="Top Risk Factors",
    )

    growth_drivers: Optional[list[str]] = Field(
        default=None,
        alias="Top Growth Drivers",
    )


# =========================================================
# 3. RETRIEVE DOCUMENTS FOR EACH KPI
# =========================================================

def retrieve_kpi_documents(
    retriever,
    company: str,
    year: int,
    kpi_name: str,
    top_k: int = 50,
):
    """
    Retrieve financial document chunks for one KPI.

    Multiple aliases are searched to support different
    annual-report formats.
    """

    documents = []

    seen = set()

    config = KPI_CONFIG[kpi_name]

    search_terms = [
        config["query"],
        *config["aliases"],
    ]

    for search_term in search_terms:

        query = (
            f"{company} annual report {year} "
            f"consolidated financial statement "
            f"{search_term}"
        )

        results = retriever.invoke(
            query=query,
            company=company,
            year=year,
            top_k=top_k,
        )

        for document in results:

            content = document.page_content

            if content not in seen:

                seen.add(content)

                documents.append(document)

    # Keyword pass: table chunks that are mostly numbers rank low in
    # semantic search even when they hold the exact KPI row.
    collection = getattr(
        getattr(retriever, "client", None), "_collection", None
    )

    if collection is not None:

        results = collection.get(
            where={
                "$and": [
                    {"company": company},
                    {"year": str(year)},
                ]
            },
            include=["documents", "metadatas"],
        )

        aliases = [alias.lower() for alias in config["aliases"]]

        for content, metadata in zip(
            results["documents"] or [],
            results["metadatas"] or [],
        ):

            if content in seen:
                continue

            if any(alias in content.lower() for alias in aliases):

                seen.add(content)

                documents.append(
                    Document(
                        page_content=content,
                        metadata=metadata or {},
                    )
                )

    return documents


# =========================================================
# 4. VERIFIED KPI VALUE FROM RETRIEVED CHUNKS
# =========================================================

def format_kpi_value(value) -> Optional[str]:
    """
    Format a parsed amount the way the database expects it.

    391035 -> "391035", -1646 -> "-1646", 6.11 -> "6.11"
    """

    if value is None:
        return None

    if isinstance(value, float) and value.is_integer():
        value = int(value)

    return str(value)


def extract_kpi_from_documents(
    documents,
    kpi_name: str,
    target_year: int,
    company: Optional[str] = None,
):
    """
    Extract one KPI from retrieved chunks with the table parser.

    Returns (value, evidence):
    - value is a string such as "391035", or None when the value
      could not be verified (missing header, conflict, ambiguity).
    - evidence is the parser result: status, unit, matched row,
      matched fiscal-year column, section, source file, confidence
      and the reason for any failure.
    """

    evidence = extract_kpi_value(
        sources=documents,
        kpi_name=kpi_name,
        target_year=target_year,
        company=company,
    )

    if evidence["status"] != STATUS_VERIFIED:
        return None, evidence

    return format_kpi_value(evidence["value"]), evidence


# =========================================================
# 5. RETRIEVE NARRATIVE CONTEXT
# =========================================================

def retrieve_narrative_context(
    retriever,
    company: str,
    year: int,
):
    """
    Retrieve report context for risk factors and growth drivers.
    """

    query = f"""
    {company} annual report {year}

    Principal risks and uncertainties.
    Risk factors.
    Business opportunities.
    Growth drivers.
    Business outlook.
    Market opportunities.
    Strategic priorities.
    """

    documents = retriever.invoke(
        query=query,
        company=company,
        year=year,
        top_k=25,
    )

    return "\n\n".join(
        document.page_content
        for document in documents
    )


# =========================================================
# 6. EXTRACT RISK FACTORS AND GROWTH DRIVERS
# =========================================================

def extract_narrative(
    company: str,
    year: int,
    context: str,
):
    """
    Use Ollama only for narrative extraction.
    Numerical financial KPIs are extracted separately.
    """

    if not context.strip():
        return {
            "Top Risk Factors": None,
            "Top Growth Drivers": None,
        }

    prompt = f"""
You are a financial report analysis assistant.

Company: {company}
Fiscal year: {year}

Use only the following annual report context:

{context}

Extract:

1. Top Risk Factors
2. Top Growth Drivers

Rules:

- Use only facts supported by the context.
- Do not invent risks or growth drivers.
- Do not treat generic statements as company-specific facts.
- Keep each item concise.
- Return an empty list if no evidence exists.
"""

    try:

        result = get_structured_completion(
            prompt=prompt,
            response_model=FinancialNarrative,
        )

        return result.model_dump(by_alias=True)

    except Exception as error:

        print("Narrative extraction failed:", error)

        return {
            "Top Risk Factors": None,
            "Top Growth Drivers": None,
        }


# =========================================================
# 7. MAIN EXTRACTION FUNCTION
# =========================================================

def print_evidence(kpi_name: str, evidence: dict) -> None:
    """Print a short, readable evidence summary for one KPI."""

    print(f"\n{kpi_name}")
    print("Status:", evidence["status"], f"({evidence['confidence']})")

    if evidence["status"] == STATUS_VERIFIED:
        print("Value:", evidence["value"], evidence["unit"])
        print("Column:", evidence["matched_column"])
        print("Section:", evidence["statement_section"])
        print("Source file:", evidence["source_file"])
        print("Row:", evidence["matched_row"][:200])

    print("Reason:", evidence["reason"])


def extract_financial_metrics(
    retriever,
    company: str,
    year: int,
) -> dict:
    """
    Main KPI extraction function.

    Interface preserved:
    extract_financial_metrics(retriever, company, year)

    The six KPI keys keep their old string values (or None), so
    database/save_metrics.py works unchanged. The full evidence for
    each KPI is returned under the extra key "KPI Evidence".
    """

    print("\nStarting KPI extraction")

    print("Company:", company)
    print("Year:", year)

    results = {}

    evidence_report = {}

    # ---------------------------------------------
    # STEP 1: Extract six numerical financial KPIs
    # ---------------------------------------------

    for kpi_name in KPI_CONFIG:

        print(f"\nRetrieving evidence: {kpi_name}")

        documents = retrieve_kpi_documents(
            retriever=retriever,
            company=company,
            year=year,
            kpi_name=kpi_name,
        )

        print("Retrieved chunks:", len(documents))

        value, evidence = extract_kpi_from_documents(
            documents=documents,
            kpi_name=kpi_name,
            target_year=year,
            company=company,
        )

        results[kpi_name] = value

        evidence_report[kpi_name] = evidence

        print("Status:", evidence["status"])
        print("Value:", value)

    # ---------------------------------------------
    # STEP 2: Extract risk factors and growth drivers
    # ---------------------------------------------

    print("\nRetrieving risk and growth context")

    narrative_context = retrieve_narrative_context(
        retriever=retriever,
        company=company,
        year=year,
    )

    narrative_results = extract_narrative(
        company=company,
        year=year,
        context=narrative_context,
    )

    results.update(narrative_results)

    # ---------------------------------------------
    # STEP 3: Print final extraction summary
    # ---------------------------------------------

    print("\n========== FINAL KPI RESULTS ==========")

    for key, value in results.items():

        print(f"{key}: {value}")

    print("\n========== EVIDENCE SUMMARY ==========")

    for key, evidence in evidence_report.items():

        print_evidence(key, evidence)

    results["KPI Evidence"] = evidence_report

    return results
