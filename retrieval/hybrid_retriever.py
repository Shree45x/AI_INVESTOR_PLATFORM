
from services.embedding_service import build_embedding_service
from vectorstore.chroma_vector_store import ChromaVectorStore


class HybridRetriever:

    def __init__(self, vector_store):

        # Existing ChromaDB collection
        self.collection = vector_store.client._collection

        # Existing vector store retriever
        self.semantic_retriever = vector_store.client

    def keyword_search(self, company, year, keywords):

        # Fetch documents belonging to the selected company and year
        results = self.collection.get(
            where={
                "$and": [
                    {"company": company},
                    {"year": str(year)}
                ]
            },
            include=["documents", "metadatas"]
        )

        matched_documents = []

        # Inspect each stored document
        for document, metadata in zip(
            results["documents"],
            results["metadatas"]
        ):

            document_lower = document.lower()

            # Check whether any financial keyword exists
            for keyword in keywords:

                if keyword.lower() in document_lower:

                    matched_documents.append({
                        "content": document,
                        "metadata": metadata
                    })

                    break

        return matched_documents

    def semantic_search(self, query, company, year, top_k=5):

        results = self.semantic_retriever.similarity_search(
            query=query,
            k=top_k,
            filter={
                "$and": [
                    {"company": company},
                    {"year": str(year)}
                ]
            }
        )

        return results

    def retrieve(self, company, year, query, keywords):

        # Step 1: Semantic search
        semantic_results = self.semantic_search(
            query=query,
            company=company,
            year=year
        )

        # Step 2: Keyword search
        keyword_results = self.keyword_search(
            company=company,
            year=year,
            keywords=keywords
        )

        # Step 3: Combine results without duplicates
        combined_results = []
        seen_content = set()

        for document in semantic_results:

            content = document.page_content

            if content not in seen_content:

                combined_results.append({
                    "content": content,
                    "metadata": document.metadata
                })

                seen_content.add(content)

        for document in keyword_results:

            content = document["content"]

            if content not in seen_content:

                combined_results.append(document)

                seen_content.add(content)

        return combined_results
