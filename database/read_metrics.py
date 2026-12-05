"""
Read financial metrics from PostgreSQL.

Routes call these functions; they never write SQL themselves.
"""

from database.connection import get_connection


def list_companies() -> list[dict]:
    """Return every (company, year) pair that has metrics stored."""

    connection = get_connection()

    try:
        cursor = connection.cursor()

        cursor.execute("""
            SELECT company, year
            FROM financial_metrics
            ORDER BY company, year;
        """)

        rows = cursor.fetchall()
        cursor.close()

    finally:
        # Always close the connection, even if the query fails
        connection.close()

    return [{"company": company, "year": year} for company, year in rows]


def get_metrics(company: str, year: int) -> dict | None:
    """
    Return all stored metrics for one company and year,
    or None if nothing is stored.

    The company match ignores upper/lower case, so "apple" finds "Apple".
    """

    connection = get_connection()

    try:
        cursor = connection.cursor()

        # %s placeholders: psycopg2 inserts the values safely.
        # NEVER build SQL with f-strings from user input (SQL injection).
        cursor.execute("""
            SELECT
                company, year,
                revenue, net_income, operating_income,
                cash_flow, total_assets, total_liabilities,
                risk_factors, growth_drivers,
                created_at
            FROM financial_metrics
            WHERE LOWER(company) = LOWER(%s)
              AND year = %s;
        """, (company, year))

        row = cursor.fetchone()

        # Column names, so we can turn the row into a dictionary
        column_names = [description[0] for description in cursor.description]

        cursor.close()

    finally:
        connection.close()

    if row is None:
        return None

    return dict(zip(column_names, row))


if __name__ == "__main__":
    # Quick check:  python -m database.read_metrics
    print(list_companies())
    print(get_metrics("apple", 2024))