
import os
import psycopg2
from dotenv import load_dotenv

# Load environment variables from .env
load_dotenv()


def get_connection():
    """
    Create and return a PostgreSQL database connection.
    """

    # Read database configuration
    db_host = os.getenv("DB_HOST")
    db_port = os.getenv("DB_PORT", "5432")
    db_name = os.getenv("DB_NAME")
    db_user = os.getenv("DB_USER")
    db_password = os.getenv("DB_PASSWORD")

    # Check whether required configuration exists
    if not all([db_host, db_name, db_user, db_password]):
        raise ValueError(
            "Missing PostgreSQL configuration in .env file."
        )

    # Connect to PostgreSQL
    connection = psycopg2.connect(
        host=db_host,
        port=int(db_port),
        database=db_name,
        user=db_user,
        password=db_password
    )

    return connection


if __name__ == "__main__":

    try:
        connection = get_connection()

        print("PostgreSQL connection successful!")

        connection.close()

        print("Database connection closed.")

    except Exception as error:
        print("Database connection failed!")
        print("Error:", error)
