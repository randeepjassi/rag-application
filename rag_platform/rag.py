from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

from rag_platform.config import (
    CHAT_MODEL_NAME,
    COLLECTION_NAME,
    EMBEDDING_MODEL_NAME,
    TOP_K,
    VECTOR_STORE_DIR,
)


def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )


def get_vector_store():

    if not VECTOR_STORE_DIR.exists():
        raise RuntimeError(
            "Vector database not found. "
            "Run: uv run python -m rag_platform.index"
        )

    return Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(VECTOR_STORE_DIR),
    )


def answer_question(question: str):

    # 1. Connect to vector database
    vector_store = get_vector_store()

    # 2. Retrieve relevant chunks
    retrieved_docs = vector_store.similarity_search(
        question,
        k=TOP_K,
    )

    # 3. Prepare context with source identifiers
    context_parts = []

    for i, doc in enumerate(retrieved_docs, start=1):

        source = doc.metadata.get("source", "unknown")

        context_parts.append(
            f"[{i}] Source: {source}\n"
            f"{doc.page_content}"
        )

    context = "\n\n".join(context_parts)

    # 4. Define generation prompt
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            """
            You are a technical documentation assistant.

            Answer the user's question using ONLY the
            provided context.

            If the context does not contain sufficient
            information, say:

            "I don't know based on the provided documents."

            Cite supporting sources using identifiers
            such as [1], [2].

            Never invent citations or unsupported facts.
            """
        ),
        (
            "human",
            """
            Question:
            {question}

            Retrieved context:
            {context}
            """
        ),
    ])

    # 5. Initialize local LLM
    llm = ChatOllama(
        model=CHAT_MODEL_NAME,
        temperature=0.0,
        reasoning=False,
    )

    # 6. Construct RAG chain
    rag_chain = (
        prompt
        | llm
        | StrOutputParser()
    )

    # 7. Generate answer
    answer = rag_chain.invoke({
        "question": question,
        "context": context,
    })

    return answer, retrieved_docs