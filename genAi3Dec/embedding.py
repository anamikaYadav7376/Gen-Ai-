from dotenv import load_dotenv
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from load import load_pdf
from chunk import split_txt

load_dotenv()


def build_vector_store(chunks):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    vector_store = InMemoryVectorStore.from_texts(
        texts=[chunk.page_content for chunk in chunks],
        embedding=embeddings

    )
    return vector_store

if __name__ == "__main__":
    text = load_pdf("sample pdf/07-Diameter.pdf")
    chunks = split_txt(text)

    vector_store = build_vector_store(chunks)

    print("Vector store created successfully!")