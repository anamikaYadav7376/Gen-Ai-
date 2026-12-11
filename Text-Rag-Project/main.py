"""CLI entry point for the Image-to-Text RAG pipeline (--fresh and --ask)."""

from __future__ import annotations

import os

# Keep terminal output clean and deterministic before importing ML libraries
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("ANONYMIZED_TELEMETRY", "False")

import argparse
import importlib.metadata
import platform
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import TextIO

from chunk import Chunk, semantic_chunk_pages
from clean import clean_pages
from config import (
    CHROMA_COLLECTION_NAME,
    CHROMA_DISTANCE_METRIC,
    CHROMA_PERSIST_DIR,
    DEFAULT_STEP7_DEMO_QUESTIONS,
    EMBEDDING_DIM,
    EMBEDDING_MODEL_NAME,
    EMBEDDING_SHORT_NAME,
    GOLDEN_CSV_PATH,
    MAX_CHUNK_CHARS,
    MIN_CHUNK_CHARS,
    PDF_PATH,
    REFUSAL_SIMILARITY_THRESHOLD,
    RESULTS_CSV_PATH,
    ROLL_NO,
    SEMANTIC_SPLIT_THRESHOLD,
    STEP6_DEMO_QUESTION,
    STUDENT_NAME,
    TERMINAL_OUTPUT_PATH,
    TOP_K,
    set_global_seeds,
)
from embed_store import (
    build_vector_store,
    embed_chunks,
    load_embedding_model,
    load_vector_store,
)
from evaluate import (
    PipelineSummary,
    QuestionEvalResult,
    load_golden_test_set,
    run_evaluation,
)
from generate import generate_answer, get_llm_display_label
from ocr_extract import check_tesseract_available, extract_pdf_with_ocr
from retrieve import BM25Index, RetrievedChunk, retrieve_hybrid


class TeeWriter:
    """Mirror stdout writes to both the console and a log file."""

    def __init__(self, stream: TextIO, log_file: TextIO) -> None:
        self._stream = stream
        self._log_file = log_file

    def write(self, data: str) -> int:
        self._stream.write(data)
        self._log_file.write(data)
        return len(data)

    def flush(self) -> None:
        self._stream.flush()
        self._log_file.flush()


def _pkg_version(pkg_name: str) -> str:
    """Return installed distribution version or 'unknown'."""
    try:
        return importlib.metadata.version(pkg_name)
    except importlib.metadata.PackageNotFoundError:
        return "not-installed"


def _format_table(headers: list[str], rows: list[list[str]]) -> list[str]:
    """Render a clean pipe-delimited ASCII table with aligned columns."""
    widths = [len(h) for h in headers]
    for row in rows:
        for idx, cell in enumerate(row):
            widths[idx] = max(widths[idx], len(cell))

    def _fmt_row(cells: list[str]) -> str:
        return " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(cells))

    lines = [_fmt_row(headers)]
    lines.append("-+-".join("-" * w for w in widths))
    for row in rows:
        lines.append(_fmt_row(row))
    return lines


def _print_step0_run_info(tesseract_version: str) -> None:
    print("========== STEP 0: RUN INFO ==========")
    print(f"Student / team : {STUDENT_NAME} ({ROLL_NO})")
    print(f"Document       : {PDF_PATH.name}")
    print(f"Python version : {platform.python_version()}")
    libs = ", ".join(
        [
            f"pymupdf=={_pkg_version('pymupdf')}",
            f"pytesseract=={_pkg_version('pytesseract')}",
            f"sentence-transformers=={_pkg_version('sentence-transformers')}",
            f"chromadb=={_pkg_version('chromadb')}",
            f"rank-bm25=={_pkg_version('rank-bm25')}",
        ]
    )
    print(f"Libraries      : {libs}")
    print(f"OCR engine     : Tesseract {tesseract_version}")
    print(f"LLM used       : {get_llm_display_label()}")
    print(f"Run started    : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print()


def _select_step7_demo_questions() -> list[tuple[str, str]]:
    """Pick Q1, Q2 (in-scope) and Q3 (out-of-scope) from golden_test_set.csv if present."""
    if not GOLDEN_CSV_PATH.exists():
        return DEFAULT_STEP7_DEMO_QUESTIONS

    try:
        questions = load_golden_test_set(GOLDEN_CSV_PATH)
    except Exception:
        return DEFAULT_STEP7_DEMO_QUESTIONS

    in_scope = [q for q in questions if not q.should_refuse]
    out_scope = [q for q in questions if q.should_refuse]

    selected: list[tuple[str, str]] = []
    if len(in_scope) >= 1:
        selected.append(("Q1", in_scope[0].question))
    if len(in_scope) >= 2:
        selected.append(("Q2", in_scope[1].question))
    if len(out_scope) >= 1:
        selected.append(("Q3", out_scope[0].question))

    return selected if len(selected) == 3 else DEFAULT_STEP7_DEMO_QUESTIONS


def _print_retrieval_table(retrieved: list[RetrievedChunk]) -> None:
    headers = ["Rank", "Chunk id", "Page", "Dense rank", "BM25 rank", "RRF score"]
    rows: list[list[str]] = []
    for item in retrieved:
        rows.append(
            [
                str(item.rank),
                item.chunk_id,
                str(item.page),
                str(item.dense_rank) if item.dense_rank is not None else "-",
                str(item.bm25_rank) if item.bm25_rank is not None else "-",
                f"{item.rrf_score:.4f}",
            ]
        )
    for line in _format_table(headers, rows):
        print(line)


def _print_eval_table(title: str, results: list[QuestionEvalResult]) -> None:
    print(f"Pipeline: {title}")
    headers = ["ID", "Hit@3", "RR", "Correctness", "Faithfulness", "Refused"]
    rows: list[list[str]] = []
    for r in results:
        rows.append(
            [
                r.qid,
                "-" if r.hit_at_3 is None else str(r.hit_at_3),
                "-" if r.rr is None else f"{r.rr:.2f}",
                "-" if r.correctness is None else f"{r.correctness:.2f}",
                "-" if r.faithfulness is None else f"{r.faithfulness:.2f}",
                "YES" if r.refused else "NO",
            ]
        )
    for line in _format_table(headers, rows):
        print(line)


def _print_summary_table(
    naive_sum: PipelineSummary,
    hybrid_sum: PipelineSummary,
) -> None:
    print("---------- SUMMARY ----------")
    headers = [
        "Pipeline",
        "Hit@3",
        "MRR",
        "Correctness",
        "Faithfulness",
        "Refusal rate",
    ]

    def _to_row(s: PipelineSummary) -> list[str]:
        return [
            s.pipeline,
            f"{s.hit_at_3:.2f}",
            f"{s.mrr:.2f}",
            f"{s.correctness:.2f}",
            f"{s.faithfulness:.2f}",
            f"{s.refusal_rate:.2f} ({s.refusal_correct} of {s.refusal_total})",
        ]

    for line in _format_table(headers, [_to_row(naive_sum), _to_row(hybrid_sum)]):
        print(line)

    print(
        f"Wrongly refused in-scope questions: "
        f"Naive {naive_sum.wrongly_refused} | Required {hybrid_sum.wrongly_refused}"
    )
    print(
        f"Average time per question: "
        f"Naive {naive_sum.avg_time_s:.3f} s | Required {hybrid_sum.avg_time_s:.3f} s"
    )
    print(f"Saved per-question results to {RESULTS_CSV_PATH.name}")


def run_fresh_pipeline() -> None:
    """Delete vector store, rebuild everything from scratch, and print Steps 0-8."""
    run_start = time.perf_counter()
    set_global_seeds()

    tesseract_version = check_tesseract_available()
    _print_step0_run_info(tesseract_version)

    # Step 1: Load & Extract
    extracted_pages = extract_pdf_with_ocr(PDF_PATH)
    print("========== STEP 1: LOAD & EXTRACT (IMAGE TO TEXT) ==========")
    print(f"File         : {PDF_PATH.name}")
    print(f"Pages loaded : {len(extracted_pages)}")
    step1_rows = [
        [
            str(p.page_number),
            str(p.text_layer_chars),
            str(p.image_count),
            str(p.ocr_chars),
            p.method,
        ]
        for p in extracted_pages
    ]
    for line in _format_table(
        ["Page", "Text layer chars", "Images", "OCR chars", "Method"],
        step1_rows,
    ):
        print(line)
    total_ocr_chars = sum(p.ocr_chars for p in extracted_pages)
    print(f"Total characters : {total_ocr_chars}")
    print()

    # Step 2: Clean
    report = clean_pages(extracted_pages)
    print("========== STEP 2: CLEAN ==========")
    print(f"Characters before cleaning : {report.chars_before}")
    print(f"Characters after cleaning  : {report.chars_after}")
    step2_rows = [
        [method, str(count)] for method, count in report.operation_counts.items()
    ]
    for line in _format_table(["Method", "Count"], step2_rows):
        print(line)
    print("--- Sample BEFORE (page 1, first 300 characters) ---")
    print(report.sample_before_p1)
    print("--- Sample AFTER (page 1, first 300 characters) ---")
    print(report.sample_after_p1)
    print()

    # Step 3: Semantic Chunking
    model = load_embedding_model(EMBEDDING_MODEL_NAME)
    chunks: list[Chunk] = semantic_chunk_pages(report.pages, model=model)
    if not chunks:
        raise RuntimeError(
            "No chunks were produced after OCR and cleaning. "
            "Check that the PDF pages contain readable text."
        )

    lengths = [len(c.text) for c in chunks]
    min_len = min(lengths)
    avg_len = sum(lengths) / len(lengths)
    max_len = max(lengths)

    print("========== STEP 3: CHUNK (SEMANTIC) ==========")
    print(f"Method           : Semantic Chunking ({EMBEDDING_SHORT_NAME})")
    print(
        f"Parameters       : cosine_threshold={SEMANTIC_SPLIT_THRESHOLD}, "
        f"min_chars={MIN_CHUNK_CHARS}, max_chars={MAX_CHUNK_CHARS}, cross_page=False"
    )
    print(f"Number of chunks : {len(chunks)}")
    print(f"Chunk length     : min {min_len} | avg {avg_len:.1f} | max {max_len}")
    for sample_idx in range(min(2, len(chunks))):
        c = chunks[sample_idx]
        print(f"--- Sample chunk {sample_idx + 1} ---")
        print(f"id: {c.chunk_id} | metadata: page {c.page}")
        print(c.text)
    print()

    # Step 4: Embed
    embeddings, embed_elapsed = embed_chunks(chunks, model)
    print("========== STEP 4: EMBED ==========")
    print(f"Model               : {EMBEDDING_MODEL_NAME}")
    print(f"Embedding dimension : {embeddings.shape[1] if embeddings.ndim == 2 else EMBEDDING_DIM}")
    print(f"Vectors created     : {len(chunks)}")
    print(f"Time taken          : {embed_elapsed:.3f} s")
    print()

    # Step 5: Vector Store
    collection = build_vector_store(
        chunks=chunks,
        embeddings=embeddings,
        persist_dir=CHROMA_PERSIST_DIR,
        collection_name=CHROMA_COLLECTION_NAME,
        distance_metric=CHROMA_DISTANCE_METRIC,
        fresh=True,
    )
    print("========== STEP 5: VECTOR STORE ==========")
    print("Store                   : ChromaDB (persistent)")
    print(f"Collection / index name : {CHROMA_COLLECTION_NAME}")
    print(f"Vectors stored          : {collection.count()}")
    print(f"Distance metric         : {CHROMA_DISTANCE_METRIC}")
    print()

    # Step 6: Retrieve (Hybrid Search)
    bm25_index = BM25Index(chunks)
    step6_hits = retrieve_hybrid(
        STEP6_DEMO_QUESTION, model, collection, bm25_index, top_k=TOP_K
    )
    print("========== STEP 6: RETRIEVE (HYBRID SEARCH) ==========")
    print(f"Question: {STEP6_DEMO_QUESTION}")
    _print_retrieval_table(step6_hits)
    print()

    # Step 7: Answers
    print("========== STEP 7: ANSWERS ==========")
    demo_questions = _select_step7_demo_questions()
    for idx, (label, question_text) in enumerate(demo_questions):
        retrieved = retrieve_hybrid(
            question_text, model, collection, bm25_index, top_k=TOP_K
        )
        gen = generate_answer(question_text, retrieved)
        ans_label = f"A{label[1:]}" if label.startswith("Q") else f"A{idx + 1}"
        src_str = ", ".join(gen.sources) if gen.sources else "none"
        refused_str = "YES" if gen.refused else "NO"

        print(f"{label}: {question_text}")
        print(f"{ans_label}: {gen.answer}")
        print(f"Sources: {src_str}")
        print(
            f"Refused: {refused_str} "
            f"(top score {gen.top_score:.2f}, threshold {gen.threshold})"
        )
        if idx < len(demo_questions) - 1:
            print("----------")
    print()

    # Step 8: Evaluation
    naive_res, naive_sum, hybrid_res, hybrid_sum = run_evaluation(
        csv_path=GOLDEN_CSV_PATH,
        results_csv_path=RESULTS_CSV_PATH,
        model=model,
        collection=collection,
        bm25_index=bm25_index,
        top_k=TOP_K,
    )
    print(f"========== STEP 8: EVALUATION (K = {TOP_K}) ==========")
    _print_eval_table("Naive RAG", naive_res)
    print()
    _print_eval_table("Required (Hybrid)", hybrid_res)
    print()
    _print_summary_table(naive_sum, hybrid_sum)
    print()

    total_elapsed = time.perf_counter() - run_start
    print(f"========== RUN COMPLETE: {total_elapsed:.1f} s ==========")


def run_ask_question(question: str) -> None:
    """Answer a single user question against the persisted ChromaDB + BM25 index."""
    set_global_seeds()
    collection, chunks = load_vector_store(
        persist_dir=CHROMA_PERSIST_DIR,
        collection_name=CHROMA_COLLECTION_NAME,
    )
    model = load_embedding_model(EMBEDDING_MODEL_NAME)
    bm25_index = BM25Index(chunks)

    retrieved = retrieve_hybrid(question, model, collection, bm25_index, top_k=TOP_K)
    gen = generate_answer(question, retrieved)

    print("========== HYBRID RETRIEVAL ==========")
    print(f"Question: {question}")
    _print_retrieval_table(retrieved)
    print()
    print("========== ANSWER ==========")
    print(f"Answer : {gen.answer}")
    print(f"Sources: {', '.join(gen.sources) if gen.sources else 'none'}")
    print(
        f"Refused: {'YES' if gen.refused else 'NO'} "
        f"(top score {gen.top_score:.2f}, threshold {gen.threshold})"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="RAG Assignment: Image-to-Text Pipeline"
    )
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument(
        "--fresh",
        action="store_true",
        help="Delete the vector store, rebuild everything, print Steps 0-8, and save terminal_output.txt.",
    )
    group.add_argument(
        "--ask",
        type=str,
        metavar='"question"',
        help="Answer a single question using the persisted vector store.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        if args.fresh:
            orig_stdout = sys.stdout
            with Path(TERMINAL_OUTPUT_PATH).open("w", encoding="utf-8") as log_file:
                sys.stdout = TeeWriter(orig_stdout, log_file)
                try:
                    run_fresh_pipeline()
                finally:
                    sys.stdout.flush()
                    sys.stdout = orig_stdout
        elif args.ask is not None:
            query = args.ask.strip()
            if not query:
                print("Error: --ask question cannot be empty.", file=sys.stderr)
                return 1
            run_ask_question(query)
        return 0
    except Exception as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
