from datetime import datetime

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel

from database.read_metrics import get_metrics, list_companies

router = APIRouter(prefix="/kpis", tags=["kpis"])


# ---------- Response shapes ----------
# Pydantic models describe exactly what the API returns.
# FastAPI uses them to validate output and to build the /docs page.

class CompanyYear(BaseModel):
    company: str
    year: int | None


class KPIResponse(BaseModel):
    company: str
    year: int | None

    # Stored as TEXT for now (e.g. "391035"), so they are strings here.
    # Phase 4 changes them to numbers with a unit.
    revenue: str | None = None
    net_income: str | None = None
    operating_income: str | None = None
    cash_flow: str | None = None
    total_assets: str | None = None
    total_liabilities: str | None = None

    risk_factors: list[str] | None = None
    growth_drivers: list[str] | None = None

    created_at: datetime | None = None


# ---------- Endpoints ----------

@router.get("", response_model=list[CompanyYear])
def get_available_companies():
    """List every company and year that has KPIs stored."""
    return list_companies()


@router.get("/{company}/{year}", response_model=KPIResponse)
def get_company_kpis(company: str, year: int):
    """Return the stored KPIs for one company and year."""

    metrics = get_metrics(company, year)

    if metrics is None:
        # 404 = "not found". The client gets a clear message, not a crash.
        raise HTTPException(
            status_code=404,
            detail=f"No KPIs stored for {company} {year}.",
        )

    return metrics