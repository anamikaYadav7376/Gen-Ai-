from embedding import load_or_build_store


def ask(store, question, k=3):
    """Return top-k matching chunks from the vector store."""
    return store.similarity_search(question, k=k)


if __name__ == "__main__":
    store = load_or_build_store("Sample pdf/The Bhagavad Gita.pdf")

    question = "What role does Krishna take on for Arjuna in the war?"
    for i, doc in enumerate(ask(store, question), 1):
        print(f"\n--- Match {i} ---")
        print(doc.page_content)
        