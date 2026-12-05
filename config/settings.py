"""
Central settings for the Investor Platform.

Every model name, URL, path and database value lives here.
Other files should import from this module instead of hardcoding values:

    from config import settings
    print(settings.OLLAMA_LLM_MODEL)

Values come from the .env file (or real environment variables).
If a value is missing, a safe default is used where one makes sense.
"""

import os
from pathlib import Path

from dotenv import load_dotenv


# --------------------------------------------------
# 1. Find the project root and load .env
# --------------------------------------------------

# settings.py lives in <root>/config/, so the root is two levels up.
# Using this instead of "the current folder" means paths work no matter
# which folder you run a script from.
PROJECT_ROOT = Path(__file__).resolve().parent.parent

load_dotenv(PROJECT_ROOT / ".env")


def _path_from_env(name: str, default: str) -> Path:
    """Read a path from .env. Relative paths are relative to the project root."""
    path = Path(os.getenv(name, default))
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


# --------------------------------------------------
# 2. Ollama (embeddings + LLM)
# --------------------------------------------------

OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")

# Must match the model the Chroma index was built with.
# If you change it, delete data/chroma_db and re-run ingestion.
OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:0.6b")

OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen2.5:7b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", "0"))

# Small sentence-transformers model used only by the semantic chunker.
CHUNKING_MODEL = os.getenv("CHUNKING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
CHUNKING_DEVICE = os.getenv("CHUNKING_DEVICE", "cpu")


# --------------------------------------------------
# 3. Paths and vector store
# --------------------------------------------------

CHROMA_PERSIST_DIR = _path_from_env("CHROMA_PERSIST_DIR", "data/chroma_db")
CHROMA_COLLECTION_NAME = os.getenv("CHROMA_COLLECTION_NAME", "financial_documents")

RAW_PDF_DIR = _path_from_env("RAW_PDF_DIR", "data/raw_pdfs")
MARKDOWN_DIR = _path_from_env("MARKDOWN_DIR", "data/markdown")


# --------------------------------------------------
# 4. PostgreSQL
# --------------------------------------------------

DB_HOST = os.getenv("DB_HOST")
DB_PORT = int(os.getenv("DB_PORT", "5432"))
DB_NAME = os.getenv("DB_NAME")
DB_USER = os.getenv("DB_USER")
DB_PASSWORD = os.getenv("DB_PASSWORD")


def check_database_settings():
    """Raise a clear error if any required DB setting is missing."""
    required = {
        "DB_HOST": DB_HOST,
        "DB_NAME": DB_NAME,
        "DB_USER": DB_USER,
        "DB_PASSWORD": DB_PASSWORD,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(
            f"Missing database settings in .env: {', '.join(missing)}. "
            "Copy .env.example to .env and fill them in."
        )

# --------------------------------------------------
# 6. API server
# --------------------------------------------------

API_HOST = os.getenv("API_HOST", "127.0.0.1")
API_PORT = int(os.getenv("API_PORT", "8000"))

# Auto-restart the server when you save a file (handy while developing)
API_RELOAD = os.getenv("API_RELOAD", "true").lower() == "true"



# --------------------------------------------------
# 5. Quick self-check:  python -m config.settings
# --------------------------------------------------

if __name__ == "__main__":
    print("PROJECT_ROOT          :", PROJECT_ROOT)
    print("OLLAMA_BASE_URL       :", OLLAMA_BASE_URL)
    print("OLLAMA_EMBEDDING_MODEL:", OLLAMA_EMBEDDING_MODEL)
    print("OLLAMA_LLM_MODEL      :", OLLAMA_LLM_MODEL)
    print("CHUNKING_MODEL        :", CHUNKING_MODEL)
    print("CHROMA_PERSIST_DIR    :", CHROMA_PERSIST_DIR)
    print("RAW_PDF_DIR           :", RAW_PDF_DIR)
    print("DB_HOST / DB_NAME     :", DB_HOST, "/", DB_NAME)
    print("DB_PASSWORD set?      :", bool(DB_PASSWORD))  # never print the password itself