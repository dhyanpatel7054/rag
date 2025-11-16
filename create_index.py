from qdrant_client import QdrantClient
from qdrant_client.models import VectorParams, Distance

# Your Qdrant Cloud credentials
QDRANT_API_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJhY2Nlc3MiOiJtIn0.TR-YMvrSgqANcCSTda4cMml4ohC5G1ivsBb88cmYnm4"
QDRANT_API_URL = "https://05664a87-1b81-4cc5-ba21-cd5af17f0393.us-west-2-0.aws.cloud.qdrant.io"

# Connect to Qdrant Cloud
client = QdrantClient(
    url=QDRANT_API_URL,
    api_key=QDRANT_API_KEY
)

collection_name = "index"  # Change if you want a different name
dimension = 768  # Match your embedding model size

# Delete existing collection if exists
if client.collection_exists(collection_name):
    print(f"⚠️ Collection '{collection_name}' exists. Deleting...")
    client.delete_collection(collection_name)

# Create a fresh collection
client.create_collection(
    collection_name=collection_name,
    vectors_config=VectorParams(
        size=dimension,
        distance=Distance.COSINE
    )
)

print(f"✅ Collection '{collection_name}' created successfully with {dimension}-dimensional vectors!")
