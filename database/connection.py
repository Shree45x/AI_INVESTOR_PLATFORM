import psycopg2

from config import settings


def get_connection():
    """Create and return a PostgreSQL database connection."""

    settings.check_database_settings()

    return psycopg2.connect(
        host=settings.DB_HOST,
        port=settings.DB_PORT,
        database=settings.DB_NAME,
        user=settings.DB_USER,
        password=settings.DB_PASSWORD,
    )


if __name__ == "__main__":

    try:
        connection = get_connection()

        print("PostgreSQL connection successful!")

        connection.close()

        print("Database connection closed.")

    except Exception as error:
        print("Database connection failed!")
        print("Error:", error)
