
import chromadb


def main():

    # Step 1: Connect to existing ChromaDB
    client = chromadb.PersistentClient(
        path="data/chroma_db"
    )

    # Step 2: Open existing collection
    collection = client.get_collection(
        name="financial_documents"
    )

    # Step 3: Fetch Microsoft documents
    results = collection.get(
        where={"company": "Microsoft"},
        include=["documents", "metadatas"]
    )

    documents = results["documents"]
    metadatas = results["metadatas"]

    print("Total Microsoft chunks:", len(documents))

    # Step 4: Check available years
    years = set()

    for metadata in metadatas:
        years.add(metadata.get("year"))

    print("\nAvailable years:", years)

    # Step 5: Search Revenue-related chunks
    keywords = [
        "revenue",
        "total revenue",
        "total net sales",
        "sales"
    ]

    print("\n========== REVENUE CHUNKS ==========")

    found = 0

    for index, document in enumerate(documents):

        text = document.lower()

        if any(keyword in text for keyword in keywords):

            found += 1

            print("\n" + "=" * 60)
            print("Chunk:", index)
            print("Company:", metadatas[index].get("company"))
            print("Year:", metadatas[index].get("year"))
            print("Section:", metadatas[index].get("section"))

            print("\nContent:")
            print(document[:2000])

            if found == 10:
                break

    print("\nTotal matching chunks displayed:", found)


if __name__ == "__main__":
    main()
