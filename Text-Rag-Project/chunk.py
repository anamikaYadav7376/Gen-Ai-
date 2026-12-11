"""Step 3: Page-aware semantic chunking using sentence embeddings."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from sentence_transformers import SentenceTransformer

from clean import CleanedPage
from config import (
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    SEMANTIC_SPLIT_THRESHOLD,
)


@dataclass
class Chunk:
    """A single document chunk with global ID, page metadata, and text."""

    chunk_id: str
    page: int
    text: str


_ABBREV_PATTERN = re.compile(
    r"\b(?:Mr|Mrs|Ms|Dr|Prof|Sr|Jr|St|No|Rs|approx|etc|vs|e\.g|i\.e|a\.m|p\.m)\.$",
    re.IGNORECASE,
)


def split_into_sentences(text: str) -> list[str]:
    """Split cleaned page text into coherent sentences without breaking abbreviations or decimals."""
    if not text.strip():
        return []

    # Preserve paragraph breaks while normalizing intra-paragraph line wraps
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    sentences: list[str] = []

    for para in paragraphs:
        single_line = re.sub(r"\s*\n\s*", " ", para).strip()
        if not single_line:
            continue

        # Candidate splits on punctuation followed by whitespace
        raw_parts = re.split(r"(?<=[.!?])\s+", single_line)
        merged: list[str] = []
        for part in raw_parts:
            part = part.strip()
            if not part:
                continue
            if merged and _ABBREV_PATTERN.search(merged[-1]):
                merged[-1] = f"{merged[-1]} {part}"
            else:
                merged.append(part)

        sentences.extend(merged)

    return sentences


def _split_oversized_segment(text: str, max_chars: int) -> list[str]:
    """Split a single long sentence at word boundaries so every piece <= max_chars."""
    if len(text) <= max_chars:
        return [text]

    words = text.split()
    pieces: list[str] = []
    current = ""
    for word in words:
        candidate = f"{current} {word}".strip() if current else word
        if len(candidate) <= max_chars:
            current = candidate
        else:
            if current:
                pieces.append(current)
            # If a single token itself exceeds max_chars, slice it safely
            if len(word) > max_chars:
                for start in range(0, len(word), max_chars):
                    pieces.append(word[start : start + max_chars])
                current = ""
            else:
                current = word
    if current:
        pieces.append(current)
    return pieces


def semantic_chunk_pages(
    pages: list[CleanedPage],
    model: SentenceTransformer,
    cosine_threshold: float = SEMANTIC_SPLIT_THRESHOLD,
    min_chars: int = MIN_CHUNK_CHARS,
    max_chars: int = MAX_CHUNK_CHARS,
) -> list[Chunk]:
    """Chunk cleaned pages semantically without ever crossing page boundaries.

    Splits when cosine similarity between neighboring sentence embeddings drops
    below `cosine_threshold`, subject to `min_chars` and `max_chars` constraints.
    Assigns global zero-padded chunk IDs prefixed by page number (e.g. p1_c00, p2_c02).
    """
    chunks: list[Chunk] = []
    global_counter = 0

    for page in pages:
        raw_sentences = split_into_sentences(page.cleaned_text)
        if not raw_sentences:
            continue

        sentences: list[str] = []
        for sent in raw_sentences:
            sentences.extend(_split_oversized_segment(sent, max_chars))

        if len(sentences) == 1:
            page_texts = [sentences[0]]
        else:
            sent_embs = model.encode(
                sentences,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            sent_embs = np.asarray(sent_embs, dtype=np.float32)

            page_texts = []
            current = sentences[0]

            for idx in range(1, len(sentences)):
                next_sent = sentences[idx]
                sim = float(np.dot(sent_embs[idx - 1], sent_embs[idx]))
                combined = f"{current} {next_sent}"

                if len(combined) > max_chars:
                    page_texts.append(current)
                    current = next_sent
                elif sim < cosine_threshold and len(current) >= min_chars:
                    page_texts.append(current)
                    current = next_sent
                else:
                    current = combined

            if current:
                page_texts.append(current)

            # Merge a trailing undersized chunk back into previous if within max_chars
            if (
                len(page_texts) >= 2
                and len(page_texts[-1]) < min_chars
                and len(page_texts[-2]) + 1 + len(page_texts[-1]) <= max_chars
            ):
                tail = page_texts.pop()
                page_texts[-1] = f"{page_texts[-1]} {tail}"

        for text_block in page_texts:
            chunk_id = f"p{page.page_number}_c{global_counter:02d}"
            chunks.append(
                Chunk(
                    chunk_id=chunk_id,
                    page=page.page_number,
                    text=text_block,
                )
            )
            global_counter += 1

    return chunks
