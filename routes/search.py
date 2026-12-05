from fastapi import APIRouter, Depends, Query
from pydantic import BaseModel

from routes.dependencies import get_retriever

router = APIRouter(tags=["search"])


class SearchResult(BaseModel):
    content: str
    company: str | None = None
    year: str | None = None
    section: str | None = None
    document_type: str | None = None
    source: str | None = None
    chunk_id: int | None = None


class SearchResponse(BaseModel):
    query: str
    company: str
    year: int
    total_matches: int          # everything the retriever found
    results: list[SearchResult]  # the top `limit` of them


@router.get("/search", response_model=SearchResponse)
def search_documents(
    q: str = Query(..., min_length=3, description="What to search for"),
    company: str = Query(..., description="Company name, e.g. Apple"),
    year: int = Query(..., ge=1900, le=2100, description="Fiscal year"),
    limit: int = Query(10, ge=1, le=50, description="How many results to return"),
    retriever=Depends(get_retriever),
):
    """Hybrid (semantic + keyword) search over the annual-report chunks."""

    documents = retriever.invoke(
        query=q,
        company=company,
        year=year,
        top_k=limit,
    )

    # Semantic matches come first, so the top of the list is the most relevant.
    top_documents = documents[:limit]

    results = [
        SearchResult(
            content=document.page_content,
            company=document.metadata.get("company"),
            year=document.metadata.get("year"),
            section=document.metadata.get("section"),
            document_type=document.metadata.get("document_type"),
            source=document.metadata.get("source_file") or document.metadata.get("source"),
            chunk_id=document.metadata.get("chunk_id"),
        )
        for document in top_documents
    ]

    return SearchResponse(
        query=q,
        company=company,
        year=year,
        total_matches=len(documents),
        results=results,
    )