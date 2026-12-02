from pypdf import PdfReader
from PIL import Image
from pytesseract import pytesseract
from pathlib import Path

base_dir = Path(__file__).resolve().parent
path = base_dir / "sample" / "08-Balanced-Binary-Tree.pdf"
output_folder = base_dir / "Output" / "images"
output_folder.mkdir(parents=True,exist_ok=True)

reader =PdfReader(path)
print(f"Number of pages in the pdf:{len(reader.pages)}")
print(f"extracting images from {path} and saving to {output_folder}")

with open (path , "w", encoding="utd-8") as