"""Steps 4 & 5: Embed chunks with all-MiniLM-L6-v2 and persist in ChromaDB."""

from __future__ import annotations

import shutil
import time
from pathlib import Path

import chromadb
import numpy as np
from chromadb import Collection
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer

from chunk import Chunk
from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DISTANCE_METRIC,
    CHROMA_PERSIST_DIR,
    EMBEDDING_MODEL_NAME,
)


def load_embedding_model(
    model_name: str = EMBEDDING_MODEL_NAME,
) -> SentenceTransformer:
    """Load the SentenceTransformer embedding model."""
    return SentenceTransformer(model_name)


def embed_chunks(
    chunks: list[Chunk],
    model: SentenceTransformer,
) -> tuple[np.ndarray, float]:
    """Encode all chunks into normalized 384-d embeddings and measure elapsed time."""
    if not chunks:
        raise ValueError("Cannot embed 0 chunks. Check OCR extraction and cleaning.")

    texts = [c.text for c in chunks]
    start = time.perf_counter()
    embeddings = model.encode(
        texts,
        normalize_embeddings=True,
        show_progress_bar=False,
    )
    elapsed = time.perf_counter() - start
    return np.asarray(embeddings, dtype=np.float32), elapsed


def build_vector_store(
    chunks: list[Chunk],
    embeddings: np.ndarray,
    persist_dir: Path = CHROMA_PERSIST_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
    distance_metric: str = CHROMA_DISTANCE_METRIC,
    fresh: bool = True,
) -> Collection:
    """Create (or reset) a persistent ChromaDB collection and store chunk vectors."""
    if fresh and persist_dir.exists():
        shutil.rmtree(persist_dir)

    persist_dir.mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )

    if fresh:
        existing_names = [
            col.name if hasattr(col, "name") else str(col)
            for col in client.list_collections()
        ]
        if collection_name in existing_names:
            client.delete_collection(name=collection_name)

    collection = client.get_or_create_collection(
        name=collection_name,
        metadata={"hnsw:space": distance_metric},
    )

    collection.upsert(
        ids=[c.chunk_id for c in chunks],
        embeddings=embeddings.tolist(),
        documents=[c.text for c in chunks],
        metadatas=[{"page": int(c.page)} for c in chunks],
    )
    return collection


def load_vector_store(
    persist_dir: Path = CHROMA_PERSIST_DIR,
    collection_name: str = CHROMA_COLLECTION_NAME,
) -> tuple[Collection, list[Chunk]]:
    """Load an existing persistent ChromaDB collection and reconstruct its Chunk objects."""
    if not persist_dir.exists():
        raise FileNotFoundError(
            f"Vector store not found at {persist_dir}. "
            "Run `python main.py --fresh` first to build the index."
        )

    client = chromadb.PersistentClient(
        path=str(persist_dir),
        settings=Settings(anonymized_telemetry=False),
    )
    try:
        collection = client.get_collection(name=collection_name)
    except Exception as exc:
        raise RuntimeError(
            f"ChromaDB collection '{collection_name}' not found in {persist_dir}. "
            "Run `python main.py --fresh` first to rebuild."
        ) from exc

    stored = collection.get(include=["documents", "metadatas"])
    ids = stored.get("ids") or []
    docs = stored.get("documents") or []
    metas = stored.get("metadatas") or []

    chunks: list[Chunk] = []
    for cid, doc, meta in zip(ids, docs, metas):
        page_val = int(meta.get("page", 0)) if isinstance(meta, dict) else 0
        chunks.append(Chunk(chunk_id=str(cid), page=page_val, text=str(doc)))

    # Sort deterministically by chunk_id counter so BM25 order matches build order
    chunks.sort(key=lambda c: _chunk_sort_key(c.chunk_id))
    return collection, chunks


def _chunk_sort_key(chunk_id: str) -> tuple[int, str]:
    """Sort key extracting global counter suffix if present (e.g. p2_c03 -> 3)."""
    if "_c" in chunk_id:
        try:
            return (int(chunk_id.split("_c")[-1]), chunk_id)
        except ValueError:
            pass
    return (0, chunk_id)
