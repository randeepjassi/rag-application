from rag_platform.rag import answer_question


def main():

    question = input("\nAsk a technical question: ").strip()

    if not question:
        print("Please enter a question.")
        return

    answer, retrieved_docs = answer_question(question)

    print("\n" + "=" * 60)
    print("GENERATED ANSWER")
    print("=" * 60)

    print(answer)

    print("\n" + "=" * 60)
    print("RETRIEVED SOURCES")
    print("=" * 60)

    for i, doc in enumerate(retrieved_docs, start=1):

        source = doc.metadata.get("source", "unknown")

        print(f"\n[{i}] {source}")
        print(f"Chunk start: {doc.metadata.get('start_index')}")


if __name__ == "__main__":
    main()