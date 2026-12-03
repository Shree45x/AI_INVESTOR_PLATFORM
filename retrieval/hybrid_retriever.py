
from langchain_core.documents import Document


class HybridRetriever:

    def __init__(self, vector_store):

        self.collection = vector_store.client._collection

        self.semantic_retriever = vector_store.client

    def keyword_search(self, company, year, keywords):

        results = self.collection.get(
            where={
                "$and": [
                    {"company": company},
                    {"year": str(year)}
                ]
            },
            include=["documents", "metadatas"]
        )

        matched = []

        for content, metadata in zip(
            results["documents"] or [],
            results["metadatas"] or []
        ):

            text = content.lower()

            if any(
                keyword.lower() in text
                for keyword in keywords
            ):

                matched.append(
                    Document(
                        page_content=content,
                        metadata=metadata or {}
                    )
                )

        return matched

    def semantic_search(
        self,
        query,
        company,
        year,
        top_k=20
    ):

        return self.semantic_retriever.similarity_search(
            query=query,
            k=top_k,
            filter={
                "$and": [
                    {"company": company},
                    {"year": str(year)}
                ]
            }
        )

    def invoke(
        self,
        query,
        company=None,
        year=None,
        top_k=20
    ):

        if not company or year is None:
            raise ValueError(
                "Company and year are required."
            )

        # Extract useful financial search terms.
        keywords = [
            word for word in query.split()
            if len(word) > 3
        ]

        semantic_results = self.semantic_search(
            query=query,
            company=company,
            year=year,
            top_k=top_k
        )

        keyword_results = self.keyword_search(
            company=company,
            year=year,
            keywords=keywords
        )

        # Combine and deduplicate.
        combined = []
        seen = set()

        for document in semantic_results + keyword_results:

            content = document.page_content

            if content not in seen:

                seen.add(content)
                combined.append(document)

        return combined
