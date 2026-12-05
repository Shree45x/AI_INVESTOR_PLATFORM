import chromadb
from config import settings

client = chromadb.PersistentClient(path=str(settings.CHROMA_PERSIST_DIR))
collection = client.get_collection(name=settings.CHROMA_COLLECTION_NAME)

print("\n========== CHROMA DATABASE ==========")
print("Total chunks:", collection.count())

for company in ["Apple", "Microsoft", "Tesla"]:
    results = collection.get(where={"company": company}, include=["metadatas"])
    print(f"\nCompany: {company}")
    print("Stored chunks:", len(results["ids"]))
    for metadata in results["metadatas"][:3]:
        print("  Year:", metadata.get("year"))
        print("  Source:", metadata.get("source_file"))
        print("  Section:", metadata.get("section"))
        print("  Content type:", metadata.get("content_type"))

print("\n========== VERIFICATION COMPLETE ==========")