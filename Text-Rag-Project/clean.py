"""Step 2: Clean OCR-extracted text using five explicit, counted operations."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from config import HEADER_FOOTER_TEXT, PAGE_NUMBER_REGEX
from ocr_extract import ExtractedPage


@dataclass
class CleanedPage:
    """Cleaned text and page metadata for a single document page."""

    page_number: int
    raw_text: str
    cleaned_text: str


@dataclass
class CleaningReport:
    """Aggregate statistics and sample previews from the cleaning pipeline."""

    chars_before: int
    chars_after: int
    operation_counts: dict[str, int]
    sample_before_p1: str
    sample_after_p1: str
    pages: list[CleanedPage]


def _normalize_text(text: str) -> tuple[str, int]:
    """Apply Unicode NFKC normalization and standardize OCR punctuation/ligatures."""
    count = 0
    normalized = unicodedata.normalize("NFKC", text)
    if normalized != text:
        count += sum(1 for a, b in zip(text, normalized) if a != b) + abs(
            len(text) - len(normalized)
        )

    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\u2212": "-",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\u00a0": " ",
    }
    for src, dst in replacements.items():
        occurrences = normalized.count(src)
        if occurrences:
            normalized = normalized.replace(src, dst)
            count += occurrences

    # Standardize line endings to \n
    crlf_count = normalized.count("\r\n") + normalized.count("\r")
    if crlf_count:
        normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
        count += crlf_count

    return normalized, count


def _remove_headers_footers(text: str, header_footer: str) -> tuple[str, int]:
    """Remove running header/footer strings (exact or minor OCR spacing variants)."""
    parts = [re.escape(part.strip()) for part in header_footer.split("|")]
    # Allow minor OCR spacing/separator variance around '|'
    pattern_str = r"\s*[\|Il]\s*".join(parts)
    pattern = re.compile(rf"(?im)^\s*{pattern_str}\s*$")
    cleaned, count = pattern.subn("", text)

    # Also catch inline occurrences if OCR merged lines
    inline_pattern = re.compile(rf"(?i){pattern_str}")
    cleaned, inline_count = inline_pattern.subn("", cleaned)
    return cleaned, count + inline_count


def _remove_page_numbers(text: str, page_regex: str) -> tuple[str, int]:
    """Remove standalone page number lines such as 'Page 1' or 'Page 2 of 3'."""
    pattern = re.compile(page_regex)
    cleaned, count = pattern.subn("", text)
    return cleaned, count


def _remove_duplicates(text: str) -> tuple[str, int]:
    """Remove duplicate non-empty lines within a page while preserving order."""
    seen: set[str] = set()
    kept_lines: list[str] = []
    removed_count = 0

    for line in text.splitlines():
        key = re.sub(r"\s+", " ", line.strip()).lower()
        if not key:
            kept_lines.append(line)
            continue
        if key in seen:
            removed_count += 1
            continue
        seen.add(key)
        kept_lines.append(line)

    return "\n".join(kept_lines), removed_count


def _remove_excess_whitespace(text: str) -> tuple[str, int]:
    """Normalize horizontal spaces, trailing line spaces, and excessive blank lines."""
    count = 0

    # Collapse multiple spaces/tabs inside lines
    cleaned, c1 = re.subn(r"[ \t]{2,}", " ", text)
    count += c1

    # Strip leading/trailing spaces on each line
    cleaned, c2 = re.subn(r"(?m)^[ \t]+|[ \t]+$", "", cleaned)
    count += c2

    # Collapse 3+ consecutive newlines into 2
    cleaned, c3 = re.subn(r"\n{3,}", "\n\n", cleaned)
    count += c3

    stripped = cleaned.strip()
    if stripped != cleaned:
        count += 1

    return stripped, count


def clean_pages(
    extracted_pages: list[ExtractedPage],
    header_footer: str = HEADER_FOOTER_TEXT,
    page_regex: str = PAGE_NUMBER_REGEX,
) -> CleaningReport:
    """Clean all extracted pages using the 5 required cleaning steps and count edits.

    Order of operations:
    1. Text Normalization (NFKC, smart quotes/dashes, ligatures, line endings)
    2. Header and Footer Removal
    3. Page Number Removal
    4. Duplicate Text Removal
    5. Whitespace Removal

    Counts are reported in the assignment order:
    Whitespace Removal, Header and Footer Removal, Page Number Removal,
    Duplicate Text Removal, Text Normalization.
    """
    counts = {
        "Whitespace Removal": 0,
        "Header and Footer Removal": 0,
        "Page Number Removal": 0,
        "Duplicate Text Removal": 0,
        "Text Normalization": 0,
    }

    chars_before = sum(len(p.text) for p in extracted_pages)
    cleaned_pages: list[CleanedPage] = []

    for page in extracted_pages:
        txt = page.text

        txt, c_norm = _normalize_text(txt)
        counts["Text Normalization"] += c_norm

        txt, c_hdr = _remove_headers_footers(txt, header_footer)
        counts["Header and Footer Removal"] += c_hdr

        txt, c_pg = _remove_page_numbers(txt, page_regex)
        counts["Page Number Removal"] += c_pg

        txt, c_dup = _remove_duplicates(txt)
        counts["Duplicate Text Removal"] += c_dup

        txt, c_ws = _remove_excess_whitespace(txt)
        counts["Whitespace Removal"] += c_ws

        cleaned_pages.append(
            CleanedPage(
                page_number=page.page_number,
                raw_text=page.text,
                cleaned_text=txt,
            )
        )

    chars_after = sum(len(p.cleaned_text) for p in cleaned_pages)
    sample_before = extracted_pages[0].text[:300] if extracted_pages else ""
    sample_after = cleaned_pages[0].cleaned_text[:300] if cleaned_pages else ""

    return CleaningReport(
        chars_before=chars_before,
        chars_after=chars_after,
        operation_counts=counts,
        sample_before_p1=sample_before,
        sample_after_p1=sample_after,
        pages=cleaned_pages,
    )
