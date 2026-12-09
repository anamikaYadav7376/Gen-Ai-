import os
from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from load import load_pdf
from chunk import split_txt

load_dotenv()


def build_vector_store(chunks):
    """Create an in-memory vector store from document chunks."""
    api_key = os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise ValueError(
            "Missing API key: set GOOGLE_API_KEY or GEMINI_API_KEY in .env"
        )

    embeddings = GoogleGenerativeAIEmbeddings(
        model="models/gemini-embedding-001",
        api_key=api_key,
    )
    return InMemoryVectorStore.from_documents(chunks, embedding=embeddings)


if __name__ == "__main__":
    text = load_pdf("sample pdf/07-Diameter.pdf")
    chunks = split_txt(text)

    vector_store = build_vector_store(chunks)

    print("Vector store created successfully!")