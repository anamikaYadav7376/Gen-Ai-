import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from load import load_pdf
from chunk import split_txt

STORE_PATH = "vector_store.json"


def get_embeddings():
    """Create the local HuggingFace embeddings client."""
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "mps"},
        encode_kwargs={"normalize_embeddings": True},
    )


def build_vector_store(chunks, persist_path=STORE_PATH):
    """Embed all chunks and save the vector store to disk."""
    print(f"Embedding {len(chunks)} chunks...")
    store = InMemoryVectorStore.from_documents(chunks, embedding=get_embeddings())
    if persist_path:
        store.dump(persist_path)
        print(f"Saved vector store to {persist_path}.")
    return store


def load_or_build_store(
    pdf_path, chunk_size=500, chunk_overlap=50, persist_path=STORE_PATH
):
    """Load cached vector store from disk, or build and save it from the PDF."""
    if os.path.exists(persist_path):
        print(f"Loading vector store from {persist_path}...")
        return InMemoryVectorStore.load(persist_path, embedding=get_embeddings())

    chunks = split_txt(load_pdf(pdf_path), chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    return build_vector_store(chunks, persist_path=persist_path)


if __name__ == "__main__":
    load_or_build_store("Sample pdf/The Bhagavad Gita.pdf")
    print("Vector store ready!")

    