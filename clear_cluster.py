from qdrant_client import QdrantClient
import os
from dotenv import load_dotenv

load_dotenv()

QDRANT_URL = os.getenv("QDRANT_API_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")
INDEX_NAME = os.getenv("INDEX_NAME")

client = QdrantClient(
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY
)

# 🚨 WARNING: This will remove the entire collection (irreversible)
client.delete_collection(collection_name=INDEX_NAME)

print(f"Collection '{INDEX_NAME}' deleted successfully!")
