from pypdf import PdfReader
from PIL import Image

reader = PdfReader("/Users/diksha/Desktop/PYTHON/sample pdf/07-Diameter.pdf")

print(len(reader.pages))

for page in reader.pages:
    text=page.extract_text()
    print(text)