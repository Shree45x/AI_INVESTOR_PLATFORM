
import hashlib
from langchain_chroma import Chroma

from config import settings


# Number of chunks processed in one batch
BATCH_SIZE = 16


class ChromaVectorStore:

    def __init__(
        self,
        embeddings,
        persist_directory=None
    ):

        # Use the configured folder unless the caller passes one explicitly
        if persist_directory is None:
            persist_directory = settings.CHROMA_PERSIST_DIR

        # Create or load persistent ChromaDB collection
        self.client = Chroma(
            collection_name=settings.CHROMA_COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(persist_directory)
        )

    def upload_chunks(
        self,
        chunks,
        embeddings,
        company,
        year,
        source_file
    ):

        if not chunks:
            print("No chunks available for storage.")
            return

        ids = []

        # Step 1: Add metadata and generate unique IDs
        for index, chunk in enumerate(chunks):

            chunk.metadata["company"] = company
            chunk.metadata["year"] = str(year)
            chunk.metadata["source_file"] = source_file

            unique_text = (
                f"{company}_{year}_{source_file}_"
                f"{index}_{chunk.page_content}"
            )

            chunk_id = hashlib.sha256(
                unique_text.encode("utf-8")
            ).hexdigest()

            ids.append(chunk_id)

        # Step 2: Calculate total batches
        total_chunks = len(chunks)

        total_batches = (
            total_chunks + BATCH_SIZE - 1
        ) // BATCH_SIZE

        print("\nStarting ChromaDB batch insertion...")

        # Step 3: Store chunks in smaller batches
        for batch_number, start in enumerate(
            range(0, total_chunks, BATCH_SIZE),
            start=1
        ):

            end = min(start + BATCH_SIZE, total_chunks)

            batch_chunks = chunks[start:end]
            batch_ids = ids[start:end]

            print(
                f"Processing batch {batch_number}/{total_batches}"
                f" | Chunks: {len(batch_chunks)}"
            )

            # ChromaDB generates embeddings through Ollama
            self.client.add_documents(
                documents=batch_chunks,
                ids=batch_ids
            )

            print(f"Batch {batch_number} stored successfully.")

        print(
            f"\nSuccessfully stored {total_chunks} chunks "
            f"for {company} ({year})."
        )


class Retriever:

    def __init__(self, client):
        self.client = client

    def invoke(
        self,
        query: str,
        company: str | None = None,
        year: int | None = None,
        top_k: int = 20
    ):

        # Build metadata filters
        filters = []

        if company:
            filters.append({
                "company": {"$eq": company}
            })

        if year is not None:
            filters.append({
                "year": {"$eq": str(year)}
            })

        # Combine filters
        if len(filters) == 2:
            where_filter = {
                "$and": filters
            }

        elif len(filters) == 1:
            where_filter = filters[0]

        else:
            where_filter = None

        # Retrieve relevant documents
        results = self.client.similarity_search(
            query=query,
            k=top_k,
            filter=where_filter
        )

        return results
