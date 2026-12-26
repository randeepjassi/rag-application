import shutil

from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_platform.config import (
    CHUNK_OVERLAP,
    CHUNK_SIZE,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    VECTOR_STORE_DIR,
)
from rag_platform.documents import load_documents


def create_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def main():

    # 1. Load documents
    documents = load_documents()

    print(f"Loaded {len(documents)} documents.")

    # 2. Split documents into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        add_start_index=True,
    )

    chunks = splitter.split_documents(documents)

    print(f"Created {len(chunks)} chunks.")

    # 3. Initialize embedding model
    embeddings = create_embeddings()

    # 4. Remove the previous baseline index.
    # This is only our generated vector database,
    # not the original documents.
    if VECTOR_STORE_DIR.exists():
        shutil.rmtree(VECTOR_STORE_DIR)

    VECTOR_STORE_DIR.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    # 5. Embed chunks and store them in Chroma
    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=COLLECTION_NAME,
        persist_directory=str(VECTOR_STORE_DIR),
        collection_metadata={"hnsw:space": "cosine"},
    )

    print("Successfully created the vector database!")


if __name__ == "__main__":
    main()