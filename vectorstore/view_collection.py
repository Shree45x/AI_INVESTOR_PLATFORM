import chromadb

from config import settings

client = chromadb.PersistentClient(path=str(settings.CHROMA_PERSIST_DIR))
collection = client.get_collection(name=settings.CHROMA_COLLECTION_NAME)