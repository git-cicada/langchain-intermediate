"""
Standalone script to delete and recreate a Pinecone index
"""
import pinecone

# Initialize Pinecone
pinecone.init(
    api_key="your-api-key",
    environment="your-environment"
)

# Delete existing index if it exists
if "your-index-name" in pinecone.list_indexes():
    pinecone.delete_index("your-index-name")

# Create new index with correct dimensions
pinecone.create_index(
    name="your-index-name",
    dimension=1536,  # Match OpenAI's embedding dimension
    metric="cosine"
)