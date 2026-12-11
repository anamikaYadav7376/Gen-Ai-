"""Step 1: Load PDF and extract text from page images via PyMuPDF and Tesseract OCR."""

from __future__ import annotations

import io
import shutil
from dataclasses import dataclass
from pathlib import Path

import fitz  # PyMuPDF
import pytesseract
from PIL import Image

from config import OCR_DPI, OCR_METHOD_LABEL


@dataclass
class ExtractedPage:
    """Represents OCR extraction results and metadata for a single PDF page."""

    page_number: int
    text_layer_chars: int
    image_count: int
    ocr_chars: int
    method: str
    text: str


def check_tesseract_available() -> str:
    """Verify Tesseract OCR binary is installed and return its version string."""
    if shutil.which("tesseract") is None:
        raise RuntimeError(
            "Tesseract OCR binary was not found on PATH.\n"
            "Install it on macOS with: brew install tesseract\n"
            "On Ubuntu/Debian with: sudo apt-get install tesseract-ocr"
        )
    try:
        version = pytesseract.get_tesseract_version()
        return str(version)
    except pytesseract.TesseractNotFoundError as exc:
        raise RuntimeError(
            "Tesseract OCR is not accessible to pytesseract. "
            "Ensure `brew install tesseract` completed and `tesseract` is in PATH."
        ) from exc


def extract_pdf_with_ocr(
    pdf_path: Path,
    dpi: int = OCR_DPI,
) -> list[ExtractedPage]:
    """Render every page of a scanned PDF at `dpi` and run Tesseract OCR.

    Args:
        pdf_path: Path to the input PDF file.
        dpi: Resolution used by PyMuPDF when rasterizing PDF pages.

    Returns:
        List of ExtractedPage objects, ordered by 1-based page number.
    """
    if not pdf_path.exists():
        raise FileNotFoundError(
            f"Input PDF not found at: {pdf_path}\n"
            "Place `hostel_handbook_scanned.pdf` in the project root folder."
        )

    check_tesseract_available()

    pages: list[ExtractedPage] = []
    doc = fitz.open(str(pdf_path))
    try:
        if doc.page_count == 0:
            raise ValueError(f"PDF '{pdf_path.name}' contains 0 pages.")

        zoom = dpi / 72.0
        matrix = fitz.Matrix(zoom, zoom)

        for idx in range(doc.page_count):
            page = doc.load_page(idx)
            page_num = idx + 1

            raw_text_layer = page.get_text("text") or ""
            text_layer_chars = len(raw_text_layer.strip())
            image_count = len(page.get_images(full=True))

            pix = page.get_pixmap(matrix=matrix, alpha=False)
            img = Image.open(io.BytesIO(pix.tobytes("png")))

            ocr_text = pytesseract.image_to_string(img) or ""
            ocr_chars = len(ocr_text)

            if ocr_chars == 0:
                print(
                    f"[WARNING] Page {page_num} produced 0 OCR characters. "
                    "Continuing gracefully with empty text."
                )

            pages.append(
                ExtractedPage(
                    page_number=page_num,
                    text_layer_chars=text_layer_chars,
                    image_count=image_count,
                    ocr_chars=ocr_chars,
                    method=OCR_METHOD_LABEL,
                    text=ocr_text,
                )
            )
    finally:
        doc.close()

    return pages
