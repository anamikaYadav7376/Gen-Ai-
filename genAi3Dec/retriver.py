from load import load_pdf
from chunk import split_txt
from embedding import build_vector_store


def ask(store, question, k=3):
    """Return top-k matching chunks from the vector store."""
    return store.similarity_search(question, k=k)


if __name__ == "__main__":
    text = load_pdf("sample pdf/07-Diameter.pdf")
    chunks = split_txt(text)
    store = build_vector_store(chunks)

    question = "What is the diameter of a binary tree?"
    for i, doc in enumerate(ask(store, question), 1):
        print(f"\n--- Match {i} ---")
        print(doc.page_content)