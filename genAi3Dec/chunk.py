from langchain_text_splitters import RecursiveCharacterTextSplitter
from load import load_pdf

def split_txt(text):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=100,
        chunk_overlap=30
    )
    chunks = splitter.create_documents([text])
    return chunks

if __name__ == "__main__":
    text = load_pdf("sample pdf/07-Diameter.pdf")

    chunks = split_txt(text)

    print(len(chunks))
    print(chunks[0].page_content)
