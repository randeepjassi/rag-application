from pathlib import Path

# Project root directory
ROOT_DIR = Path(__file__).resolve().parents[1]

# Directory containing technical documents
DATA_DIR = ROOT_DIR / "data" / "documents"

# Where Chroma stores the vector database
VECTOR_STORE_DIR = ROOT_DIR / "storage" / "chroma_baseline"

# Embedding model
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

# Local LLM
CHAT_MODEL_NAME = "qwen3:4b"

# Initial chunking configuration
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120

# Number of chunks to retrieve
TOP_K = 4

# Chroma collection
COLLECTION_NAME = "rag_baseline"