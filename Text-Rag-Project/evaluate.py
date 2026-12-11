"""Step 8: Evaluate Naive RAG vs Required (Hybrid) over golden_test_set.csv."""

from __future__ import annotations

import csv
import re
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from chromadb import Collection
from sentence_transformers import SentenceTransformer

from chunk import split_into_sentences
from config import (
    FAITHFULNESS_SEMANTIC_THRESHOLD,
    FAITHFULNESS_TOKEN_OVERLAP_THRESHOLD,
    TOP_K,
)
from generate import call_llm, generate_answer, is_llm_configured
from retrieve import BM25Index, RetrievedChunk, retrieve_dense, retrieve_hybrid

_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "has",
    "have",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "to",
    "was",
    "were",
    "will",
    "with",
}


@dataclass
class GoldenQuestion:
    """Single row from golden_test_set.csv."""

    qid: str
    question: str
    reference_answer: str
    gold_page: int | None
    should_refuse: bool


@dataclass
class QuestionEvalResult:
    """Per-question evaluation metrics for one pipeline."""

    pipeline: str
    qid: str
    question: str
    gold_page: int | None
    should_refuse: bool
    hit_at_3: int | None
    rr: float | None
    correctness: float | None
    faithfulness: float | None
    refused: bool
    top_score: float
    retrieved_chunks: list[str]
    latency_s: float
    answer: str


@dataclass
class PipelineSummary:
    """Aggregate metrics across all test questions for one pipeline."""

    pipeline: str
    hit_at_3: float
    mrr: float
    correctness: float
    faithfulness: float
    refusal_correct: int
    refusal_total: int
    refusal_rate: float
    wrongly_refused: int
    avg_time_s: float


def _parse_bool(val: str) -> bool:
    return str(val).strip().lower() in {"true", "1", "yes", "y"}


def _parse_int_or_none(val: str) -> int | None:
    cleaned = str(val).strip()
    if not cleaned or cleaned in {"-", "na", "n/a", "none", "null"}:
        return None
    try:
        return int(float(cleaned))
    except ValueError:
        return None


def load_golden_test_set(csv_path: Path) -> list[GoldenQuestion]:
    """Load and validate golden_test_set.csv."""
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Golden test set not found at: {csv_path}\n"
            "Place `golden_test_set.csv` in the project root folder."
        )

    required_cols = {"id", "question", "reference_answer", "gold_page", "should_refuse"}
    questions: list[GoldenQuestion] = []

    with csv_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames:
            raise ValueError(f"CSV file '{csv_path.name}' is empty.")
        missing = required_cols - {col.strip() for col in reader.fieldnames}
        if missing:
            raise ValueError(
                f"CSV '{csv_path.name}' is missing required columns: {sorted(missing)}"
            )

        for row in reader:
            should_refuse = _parse_bool(row["should_refuse"])
            gold_page = None if should_refuse else _parse_int_or_none(row["gold_page"])
            questions.append(
                GoldenQuestion(
                    qid=str(row["id"]).strip(),
                    question=str(row["question"]).strip(),
                    reference_answer=str(row["reference_answer"]).strip(),
                    gold_page=gold_page,
                    should_refuse=should_refuse,
                )
            )

    if not questions:
        raise ValueError(f"No questions found in {csv_path.name}.")
    return questions


def _strip_citations(text: str) -> str:
    """Remove [page N] citation markers before lexical scoring."""
    return re.sub(r"\[page\s+\d+\]", "", text, flags=re.IGNORECASE).strip()


def _normalize_tokens(text: str) -> list[str]:
    return re.findall(r"\b\w+\b", _strip_citations(text).lower())


def compute_token_f1(prediction: str, reference: str) -> float:
    """Compute token-level F1 score between prediction and reference answer."""
    pred_tokens = _normalize_tokens(prediction)
    ref_tokens = _normalize_tokens(reference)
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0

    pred_counts: dict[str, int] = {}
    for tok in pred_tokens:
        pred_counts[tok] = pred_counts.get(tok, 0) + 1

    ref_counts: dict[str, int] = {}
    for tok in ref_tokens:
        ref_counts[tok] = ref_counts.get(tok, 0) + 1

    common = sum(min(pred_counts[t], ref_counts.get(t, 0)) for t in pred_counts)
    if common == 0:
        return 0.0

    precision = common / len(pred_tokens)
    recall = common / len(ref_tokens)
    return (2.0 * precision * recall) / (precision + recall)


def _llm_judge_correctness(
    question: str,
    prediction: str,
    reference: str,
) -> float:
    """Use configured LLM to score answer correctness in [0, 1], with F1 fallback."""
    system_prompt = (
        "You are an impartial grading judge. Compare the candidate answer against "
        "the reference answer for the given question. Respond with ONLY a single "
        "decimal number between 0.0 and 1.0 (e.g. 0.0, 0.5, 1.0)."
    )
    user_prompt = (
        f"Question: {question}\n"
        f"Reference Answer: {reference}\n"
        f"Candidate Answer: {prediction}\n\n"
        "Score (0.0 to 1.0):"
    )
    try:
        raw = call_llm(system_prompt, user_prompt)
        match = re.search(r"(?:1(?:\.0+)?|0(?:\.\d+)?)", raw)
        if match:
            return max(0.0, min(1.0, float(match.group(0))))
    except Exception:
        pass
    return compute_token_f1(prediction, reference)


def compute_faithfulness(
    answer: str,
    retrieved: list[RetrievedChunk],
    model: SentenceTransformer,
) -> float:
    """Compute share of answer sentences supported by the retrieved context."""
    cleaned_answer = _strip_citations(answer)
    sentences = split_into_sentences(cleaned_answer)
    if not sentences:
        return 0.0
    if not retrieved:
        return 0.0

    context_text = " ".join(c.text for c in retrieved)
    context_tokens = set(_normalize_tokens(context_text))

    context_sentences: list[str] = []
    for chunk in retrieved:
        context_sentences.extend(split_into_sentences(chunk.text))
    if not context_sentences:
        context_sentences = [c.text for c in retrieved]

    ctx_embs = np.asarray(
        model.encode(context_sentences, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )
    ans_embs = np.asarray(
        model.encode(sentences, normalize_embeddings=True, show_progress_bar=False),
        dtype=np.float32,
    )

    supported = 0
    for idx, sent in enumerate(sentences):
        tokens = [t for t in _normalize_tokens(sent) if t not in _STOPWORDS]
        if not tokens:
            tokens = _normalize_tokens(sent)

        overlap_ratio = (
            sum(1 for t in tokens if t in context_tokens) / len(tokens)
            if tokens
            else 0.0
        )
        max_sem_sim = float(np.max(np.dot(ctx_embs, ans_embs[idx])))

        if (
            overlap_ratio >= FAITHFULNESS_TOKEN_OVERLAP_THRESHOLD
            or max_sem_sim >= FAITHFULNESS_SEMANTIC_THRESHOLD
        ):
            supported += 1

    return supported / len(sentences)


def _evaluate_single_pipeline(
    pipeline_name: str,
    questions: list[GoldenQuestion],
    model: SentenceTransformer,
    collection: Collection,
    bm25_index: BM25Index | None,
    top_k: int = TOP_K,
) -> tuple[list[QuestionEvalResult], PipelineSummary]:
    """Run one retrieval+generation pipeline over all golden questions."""
    results: list[QuestionEvalResult] = []
    use_llm_judge = is_llm_configured()

    for q in questions:
        t0 = time.perf_counter()
        if bm25_index is None:
            retrieved = retrieve_dense(q.question, model, collection, top_k=top_k)
        else:
            retrieved = retrieve_hybrid(
                q.question, model, collection, bm25_index, top_k=top_k
            )

        gen = generate_answer(q.question, retrieved)
        latency = time.perf_counter() - t0

        if q.should_refuse:
            hit: int | None = None
            rr: float | None = None
            correctness: float | None = None
            faithfulness: float | None = None
        else:
            pages = [c.page for c in retrieved]
            hit = 1 if (q.gold_page is not None and q.gold_page in pages) else 0
            rr = 0.0
            if q.gold_page is not None:
                for rank_idx, p_num in enumerate(pages, start=1):
                    if p_num == q.gold_page:
                        rr = 1.0 / rank_idx
                        break

            if gen.refused:
                correctness = 0.0
                faithfulness = 0.0
            else:
                if use_llm_judge:
                    correctness = _llm_judge_correctness(
                        q.question, gen.answer, q.reference_answer
                    )
                else:
                    correctness = compute_token_f1(gen.answer, q.reference_answer)
                faithfulness = compute_faithfulness(gen.answer, retrieved, model)

        results.append(
            QuestionEvalResult(
                pipeline=pipeline_name,
                qid=q.qid,
                question=q.question,
                gold_page=q.gold_page,
                should_refuse=q.should_refuse,
                hit_at_3=hit,
                rr=rr,
                correctness=correctness,
                faithfulness=faithfulness,
                refused=gen.refused,
                top_score=gen.top_score,
                retrieved_chunks=[c.chunk_id for c in retrieved],
                latency_s=latency,
                answer=gen.answer,
            )
        )

    in_scope = [r for r in results if not r.should_refuse]
    out_scope = [r for r in results if r.should_refuse]

    avg_hit = (
        sum(r.hit_at_3 or 0 for r in in_scope) / len(in_scope) if in_scope else 0.0
    )
    mrr = sum(r.rr or 0.0 for r in in_scope) / len(in_scope) if in_scope else 0.0
    avg_corr = (
        sum(r.correctness or 0.0 for r in in_scope) / len(in_scope)
        if in_scope
        else 0.0
    )
    avg_faith = (
        sum(r.faithfulness or 0.0 for r in in_scope) / len(in_scope)
        if in_scope
        else 0.0
    )

    ref_correct = sum(1 for r in out_scope if r.refused)
    ref_total = len(out_scope)
    ref_rate = ref_correct / ref_total if ref_total else 0.0
    wrongly_refused = sum(1 for r in in_scope if r.refused)
    avg_time = sum(r.latency_s for r in results) / len(results) if results else 0.0

    summary = PipelineSummary(
        pipeline=pipeline_name,
        hit_at_3=avg_hit,
        mrr=mrr,
        correctness=avg_corr,
        faithfulness=avg_faith,
        refusal_correct=ref_correct,
        refusal_total=ref_total,
        refusal_rate=ref_rate,
        wrongly_refused=wrongly_refused,
        avg_time_s=avg_time,
    )
    return results, summary


def run_evaluation(
    csv_path: Path,
    results_csv_path: Path,
    model: SentenceTransformer,
    collection: Collection,
    bm25_index: BM25Index,
    top_k: int = TOP_K,
) -> tuple[
    list[QuestionEvalResult],
    PipelineSummary,
    list[QuestionEvalResult],
    PipelineSummary,
]:
    """Evaluate Naive RAG vs Required (Hybrid) over golden_test_set.csv and save results.csv."""
    questions = load_golden_test_set(csv_path)

    naive_results, naive_summary = _evaluate_single_pipeline(
        pipeline_name="Naive RAG",
        questions=questions,
        model=model,
        collection=collection,
        bm25_index=None,
        top_k=top_k,
    )
    hybrid_results, hybrid_summary = _evaluate_single_pipeline(
        pipeline_name="Required (Hybrid)",
        questions=questions,
        model=model,
        collection=collection,
        bm25_index=bm25_index,
        top_k=top_k,
    )

    save_results_csv(results_csv_path, naive_results + hybrid_results)
    return naive_results, naive_summary, hybrid_results, hybrid_summary


def save_results_csv(path: Path, rows: list[QuestionEvalResult]) -> None:
    """Persist per-question evaluation results for both pipelines to CSV."""
    fieldnames = [
        "pipeline",
        "id",
        "question",
        "gold_page",
        "should_refuse",
        "hit_at_3",
        "rr",
        "correctness",
        "faithfulness",
        "refused",
        "top_score",
        "retrieved_chunks",
        "latency_s",
        "answer",
    ]
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow(
                {
                    "pipeline": r.pipeline,
                    "id": r.qid,
                    "question": r.question,
                    "gold_page": r.gold_page if r.gold_page is not None else "-",
                    "should_refuse": r.should_refuse,
                    "hit_at_3": r.hit_at_3 if r.hit_at_3 is not None else "-",
                    "rr": f"{r.rr:.2f}" if r.rr is not None else "-",
                    "correctness": (
                        f"{r.correctness:.2f}" if r.correctness is not None else "-"
                    ),
                    "faithfulness": (
                        f"{r.faithfulness:.2f}" if r.faithfulness is not None else "-"
                    ),
                    "refused": "YES" if r.refused else "NO",
                    "top_score": f"{r.top_score:.4f}",
                    "retrieved_chunks": ", ".join(r.retrieved_chunks),
                    "latency_s": f"{r.latency_s:.4f}",
                    "answer": r.answer,
                }
            )
