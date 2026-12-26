from langchain_core.documents import Document

from rag_platform.config import DATA_DIR


def load_documents() -> list[Document]:
    documents = []

    for file_path in sorted(DATA_DIR.rglob("*.md")):
        content = file_path.read_text(encoding="utf-8").strip()

        if not content:
            continue

        document = Document(
            page_content=content,
            metadata={
                "source": file_path.relative_to(DATA_DIR).as_posix(),
                "file_type": "markdown",
            },
        )

        documents.append(document)

    if not documents:
        raise FileNotFoundError(
            f"No Markdown documents found in {DATA_DIR}"
        )

    return documents