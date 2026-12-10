from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf

def split_txt(text, chunk_size=100, chunk_overlap=30):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    chunks = splitter.create_documents([text])
    return chunks

if __name__ == "__main__":
    text = load_pdf("Sample pdf/The Bhagavad Gita.pdf")

    chunks = split_txt(text)

    print(len(chunks))
    print(chunks[0].page_content)

    