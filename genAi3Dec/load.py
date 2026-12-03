from pypdf import PdfReader

def load_pdf(path):
    reader = PdfReader(path)
    text =""
    for page in reader.pages:
        text += page.extract_text()
    return text

if __name__ == "__main__":
    text = load_pdf("sample pdf/07-Diameter.pdf")
    print(text[:300])

