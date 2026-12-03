
import json

from database.connection import get_connection


# --------------------------------------------------
# STEP 1: Create financial metrics table
# --------------------------------------------------

def create_table():

    connection = get_connection()
    cursor = connection.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS financial_metrics (

            id SERIAL PRIMARY KEY,

            company VARCHAR(255) NOT NULL,
            year INTEGER,

            revenue TEXT,
            net_income TEXT,
            operating_income TEXT,
            cash_flow TEXT,
            total_assets TEXT,
            total_liabilities TEXT,

            risk_factors JSONB,
            growth_drivers JSONB,

            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,

            UNIQUE(company, year)
        );
    """)

    connection.commit()

    cursor.close()
    connection.close()

    print("Financial metrics table created successfully.")


# --------------------------------------------------
# STEP 2: Save financial metrics
# --------------------------------------------------

def save_metrics(company, year, metrics):

    connection = get_connection()
    cursor = connection.cursor()

    # Convert Python lists into JSON strings.
    risk_factors = metrics.get("Top Risk Factors")
    growth_drivers = metrics.get("Top Growth Drivers")

    if risk_factors is not None:
        risk_factors = json.dumps(risk_factors)

    if growth_drivers is not None:
        growth_drivers = json.dumps(growth_drivers)

    cursor.execute("""
        INSERT INTO financial_metrics (

            company,
            year,

            revenue,
            net_income,
            operating_income,
            cash_flow,
            total_assets,
            total_liabilities,

            risk_factors,
            growth_drivers
        )

        VALUES (
            %s, %s, %s, %s, %s,
            %s, %s, %s, %s, %s
        )

        ON CONFLICT (company, year)

        
    DO UPDATE SET

        revenue = COALESCE(
            EXCLUDED.revenue,
            financial_metrics.revenue
        ),

        net_income = COALESCE(
            EXCLUDED.net_income,
            financial_metrics.net_income
        ),

        operating_income = COALESCE(
            EXCLUDED.operating_income,
            financial_metrics.operating_income
        ),

        cash_flow = COALESCE(
            EXCLUDED.cash_flow,
            financial_metrics.cash_flow
        ),

        total_assets = COALESCE(
            EXCLUDED.total_assets,
            financial_metrics.total_assets
        ),

        total_liabilities = COALESCE(
            EXCLUDED.total_liabilities,
            financial_metrics.total_liabilities
        ),

        risk_factors = COALESCE(
            EXCLUDED.risk_factors,
            financial_metrics.risk_factors
        ),

        growth_drivers = COALESCE(
            EXCLUDED.growth_drivers,
            financial_metrics.growth_drivers
        );

    """, (

        company,
        year,

        metrics.get("Revenue"),
        metrics.get("Net Income"),
        metrics.get("Operating Income"),
        metrics.get("Cash Flow from Operating Activities"),
        metrics.get("Total Assets"),
        metrics.get("Total Liabilities"),

        risk_factors,
        growth_drivers
    ))

    connection.commit()

    cursor.close()
    connection.close()

    print(f"Metrics saved for {company} ({year}).")


# --------------------------------------------------
# STEP 3: Allow direct table creation
# --------------------------------------------------

if __name__ == "__main__":
    create_table()
