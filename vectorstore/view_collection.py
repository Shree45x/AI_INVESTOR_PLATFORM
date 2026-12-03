import chromadb

# Connect to the existing persistent database
client = chromadb.PersistentClient(
    path="data/chroma_db"
)

# Get our financial documents collection
collection = client.get_collection(
    name="financial_documents"
)

print("\n========== CHROMA DATABASE ==========")

# Display total stored chunks
print("Total chunks:", collection.count())

# Check each company's stored chunks
companies = ["Apple", "Microsoft", "Tesla"]

for company in companies:

    results = collection.get(
        where={"company": company},
        include=["metadatas"]
    )

    print(f"\nCompany: {company}")
    print("Stored chunks:", len(results["ids"]))

    # Display three sample records
    for metadata in results["metadatas"][:3]:

        print("  Year:", metadata.get("year"))
        print("  Source:", metadata.get("source_file"))
        print("  Section:", metadata.get("section"))
        print("  Content type:", metadata.get("content_type"))

print("\n========== VERIFICATION COMPLETE ==========")