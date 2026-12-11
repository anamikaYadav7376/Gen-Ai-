"""Step 6: Dense, BM25, and Hybrid (Reciprocal Rank Fusion) retrieval."""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from chromadb import Collection
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from chunk import Chunk
from config import DENSE_CANDIDATE_K, RRF_K, TOP_K


@dataclass
class RetrievedChunk:
    """A retrieved chunk with dense similarity and per-retriever rank metadata."""

    rank: int
    chunk_id: str
    page: int
    text: str
    dense_similarity: float
    dense_rank: int | None
    bm25_rank: int | None
    rrf_score: float


def tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokenizer for BM25 indexing and querying."""
    return re.findall(r"\b\w+\b", text.lower())


class BM25Index:
    """In-memory BM25Okapi index over document chunks."""

    def __init__(self, chunks: list[Chunk]) -> None:
        self.chunks = chunks
        self.tokenized_corpus = [tokenize(c.text) for c in chunks]
        self.bm25 = BM25Okapi(self.tokenized_corpus) if chunks else None

    def rank_chunks(self, query: str) -> dict[str, int]:
        """Return 1-based BM25 rank for chunks with positive BM25 score."""
        if not self.bm25 or not self.chunks:
            return {}
        query_tokens = tokenize(query)
        if not query_tokens:
            return {}

        scores = self.bm25.get_scores(query_tokens)
        positive_items = [
            (self.chunks[idx].chunk_id, float(score))
            for idx, score in enumerate(scores)
            if float(score) > 0.0
        ]
        positive_items.sort(key=lambda item: (-item[1], item[0]))
        return {
            chunk_id: rank
            for rank, (chunk_id, _) in enumerate(positive_items, start=1)
        }


def _query_dense_candidates(
    query_embedding: list[float],
    collection: Collection,
    n_results: int,
) -> dict[str, tuple[int, float, int, str]]:
    """Query ChromaDB and map chunk_id -> (dense_rank, dense_similarity, page, text)."""
    total = collection.count()
    if total == 0:
        return {}

    k = min(n_results, total)
    res = collection.query(
        query_embeddings=[query_embedding],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )

    ids = (res.get("ids") or [[]])[0]
    docs = (res.get("documents") or [[]])[0]
    metas = (res.get("metadatas") or [[]])[0]
    dists = (res.get("distances") or [[]])[0]

    candidates: dict[str, tuple[int, float, int, str]] = {}
    for rank, (cid, doc, meta, dist) in enumerate(
        zip(ids, docs, metas, dists), start=1
    ):
        similarity = 1.0 - float(dist)
        page_num = int(meta.get("page", 0)) if isinstance(meta, dict) else 0
        candidates[str(cid)] = (rank, similarity, page_num, str(doc))
    return candidates


def retrieve_dense(
    query: str,
    model: SentenceTransformer,
    collection: Collection,
    top_k: int = TOP_K,
) -> list[RetrievedChunk]:
    """Plain top-K dense cosine retrieval (Naive RAG baseline)."""
    query_emb = np.asarray(
        model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )[0].tolist()

    candidates = _query_dense_candidates(query_emb, collection, n_results=top_k)
    ordered = sorted(candidates.items(), key=lambda item: item[1][0])

    results: list[RetrievedChunk] = []
    for cid, (dense_rank, sim, page_num, doc) in ordered[:top_k]:
        results.append(
            RetrievedChunk(
                rank=dense_rank,
                chunk_id=cid,
                page=page_num,
                text=doc,
                dense_similarity=sim,
                dense_rank=dense_rank,
                bm25_rank=None,
                rrf_score=0.0,
            )
        )
    return results


def retrieve_hybrid(
    query: str,
    model: SentenceTransformer,
    collection: Collection,
    bm25_index: BM25Index,
    top_k: int = TOP_K,
    rrf_k: int = RRF_K,
    dense_candidate_k: int = DENSE_CANDIDATE_K,
) -> list[RetrievedChunk]:
    """Hybrid retrieval combining dense Chroma search and BM25 via RRF (k=60)."""
    query_emb = np.asarray(
        model.encode(
            [query],
            normalize_embeddings=True,
            show_progress_bar=False,
        ),
        dtype=np.float32,
    )[0].tolist()

    total_docs = collection.count()
    dense_map = _query_dense_candidates(
        query_emb,
        collection,
        n_results=max(dense_candidate_k, total_docs),
    )
    bm25_ranks = bm25_index.rank_chunks(query)

    chunk_lookup: dict[str, Chunk] = {c.chunk_id: c for c in bm25_index.chunks}
    all_candidate_ids = set(dense_map.keys()) | set(bm25_ranks.keys())

    scored: list[RetrievedChunk] = []
    for cid in all_candidate_ids:
        dense_info = dense_map.get(cid)
        d_rank = dense_info[0] if dense_info is not None else None
        d_sim = dense_info[1] if dense_info is not None else 0.0
        b_rank = bm25_ranks.get(cid)

        rrf_score = 0.0
        if d_rank is not None:
            rrf_score += 1.0 / (rrf_k + d_rank)
        if b_rank is not None:
            rrf_score += 1.0 / (rrf_k + b_rank)

        if dense_info is not None:
            page_num = dense_info[2]
            text = dense_info[3]
        elif cid in chunk_lookup:
            page_num = chunk_lookup[cid].page
            text = chunk_lookup[cid].text
        else:
            continue

        scored.append(
            RetrievedChunk(
                rank=0,
                chunk_id=cid,
                page=page_num,
                text=text,
                dense_similarity=d_sim,
                dense_rank=d_rank,
                bm25_rank=b_rank,
                rrf_score=rrf_score,
            )
        )

    scored.sort(
        key=lambda item: (
            -item.rrf_score,
            item.dense_rank if item.dense_rank is not None else 999_999,
            item.bm25_rank if item.bm25_rank is not None else 999_999,
            item.chunk_id,
        )
    )

    top_results = scored[:top_k]
    for idx, item in enumerate(top_results, start=1):
        item.rank = idx
    return top_results
