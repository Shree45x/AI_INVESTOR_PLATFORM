
from pathlib import Path
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer

from services.embedding_service import build_embedding_service
from ingestion.pdf_to_markdown import PDFToMarkdownConverter
from ingestion.semantic_chunker import chunk_markdown

from vectorstore.chroma_vector_store import (
    ChromaVectorStore,
    Retriever
)

from rag.kpi_extractor_rag import extract_financial_metrics
from database.save_metrics import save_metrics


load_dotenv()


def parse_company_year(pdf_file: Path):

    parts = pdf_file.stem.split("_")

    if parts[0].isdigit():
        year = parts[0]
        company = parts[-1]
    else:
        company = parts[0]
        year = ""

    return company, year


def ingest_document(pdf_path, embeddings, chunking_model, vector_store):

    pdf_file = Path(pdf_path)

    company, year = parse_company_year(pdf_file)

    print(f"\nProcessing: {pdf_file.name}")
    print(f"Company: {company}, Year: {year}")

    # Step 1: Convert PDF into Markdown
    converter = PDFToMarkdownConverter()

    markdown_file = converter.convert_pdf(
        pdf_path=str(pdf_file),
        output_dir="data/markdown"
    )

    # Step 2: Generate chunks
    chunks = chunk_markdown(
        markdown_file=markdown_file,
        embeddings=chunking_model
    )

    print("Generated chunks:", len(chunks))

    if not chunks:
        print("No chunks generated.")
        return

    # Step 3: Store chunks in ChromaDB
    vector_store.upload_chunks(
        chunks=chunks,
        embeddings=embeddings,
        company=company,
        year=year,
        source_file=pdf_file.name
    )

    # Step 4: Retrieve financial information
    retriever = Retriever(vector_store.client)

    metrics = extract_financial_metrics(
        retriever=retriever,
        company=company,
        year=int(year) if year.isdigit() else None
    )

    # Step 5: Save financial metrics
    if metrics:
        save_metrics(
            company=company,
            year=int(year) if year.isdigit() else None,
            metrics=metrics
        )

    print(f"Completed ingestion: {pdf_file.name}")


def ingest_directory(input_dir):

    # Initialize Ollama embeddings
    embeddings = build_embedding_service()

    # The chunker uses a SentenceTransformer tokenizer and encode method.
    chunking_model = SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        device="cpu"
    )

    # Initialize ChromaDB
    vector_store = ChromaVectorStore(
        embeddings=embeddings,
        persist_directory="data/chroma_db"
    )

    # Find PDFs
    pdf_files = list(Path(input_dir).glob("*.pdf"))

    print(f"Found {len(pdf_files)} PDF files")

    for pdf_file in pdf_files:

        ingest_document(
            pdf_path=str(pdf_file),
            embeddings=embeddings,
            chunking_model=chunking_model,
            vector_store=vector_store
        )


if __name__ == "__main__":

    ingest_directory("data/raw_pdfs")
