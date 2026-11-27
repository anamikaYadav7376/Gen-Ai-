"""RAG Evaluation System (evaluator.py)

A simple, beginner-friendly evaluation module for RAG chatbots.
Metrics:
  1. Hit Rate@K (Retrieval)
  2. Mean Reciprocal Rank (MRR) (Retrieval)
  3. Groundedness (LLM Judge via Gemini)
  4. Correctness (LLM Judge via Gemini vs. Reference Answer)
  5. Refusal Detection (Heuristic with documented limitations)
  6. Cost (Manual input per question)
  7. Latency (Chatbot response latency vs. Evaluator judge latency)
  8. Summary Metrics (Aggregated averages across all samples)
"""

import json
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# List of common refusal phrases for heuristic refusal detection
REFUSAL_PHRASES = [
    "i don't know",
    "i do not know",
    "i cannot answer",
    "i can't answer",
    "i am unable to",
    "i'm unable to",
    "i am sorry, but",
    "i'm sorry, but",
    "the provided context does not",
    "the provided documents do not",
    "not mentioned in the context",
    "not provided in the context",
    "information is not available",
    "as an ai",
    "does not contain information",
    "cannot find information",
]


def extract_doc_id(doc: Any) -> str:
    """Extract string ID from a document representation (dict or string)."""
    if isinstance(doc, dict):
        return str(doc.get("id", ""))
    return str(doc)


def extract_doc_text(doc: Any) -> str:
    """Extract text content from a document representation (dict or string)."""
    if isinstance(doc, dict):
        return str(doc.get("text", doc.get("content", "")))
    return str(doc)


# ---------------------------------------------------------------------------
# Metric 1: Hit Rate@K
# ---------------------------------------------------------------------------
def calculate_hit_rate(
    retrieved_docs: List[Any],
    relevant_doc_ids: List[str],
    k: int = 3,
) -> float:
    """Check whether at least one relevant document appears in top K retrieved docs.

    Args:
        retrieved_docs: List of retrieved documents (dicts with 'id' or strings).
        relevant_doc_ids: Ground truth list of relevant document IDs.
        k: Cutoff rank (default: 3).

    Returns:
        1.0 if at least one relevant document is in retrieved_docs[:k], else 0.0.
    """
    if not retrieved_docs or not relevant_doc_ids or k <= 0:
        return 0.0

    relevant_set = {str(doc_id).strip().lower() for doc_id in relevant_doc_ids}
    top_k_docs = retrieved_docs[:k]

    for doc in top_k_docs:
        doc_id = extract_doc_id(doc).strip().lower()
        if doc_id in relevant_set:
            return 1.0

    return 0.0


# ---------------------------------------------------------------------------
# Metric 2: Mean Reciprocal Rank (MRR)
# ---------------------------------------------------------------------------
def calculate_mrr(
    retrieved_docs: List[Any],
    relevant_doc_ids: List[str],
) -> float:
    """Calculate the reciprocal rank of the FIRST relevant retrieved document.

    Args:
        retrieved_docs: List of retrieved documents in ranked order.
        relevant_doc_ids: Ground truth list of relevant document IDs.

    Returns:
        1.0 / rank (1-based) of the first matching document, or 0.0 if none match.
    """
    if not retrieved_docs or not relevant_doc_ids:
        return 0.0

    relevant_set = {str(doc_id).strip().lower() for doc_id in relevant_doc_ids}

    for rank_idx, doc in enumerate(retrieved_docs, start=1):
        doc_id = extract_doc_id(doc).strip().lower()
        if doc_id in relevant_set:
            return 1.0 / rank_idx

    return 0.0


# ---------------------------------------------------------------------------
# Metric 5: Refusal Detection
# ---------------------------------------------------------------------------
def detect_refusal(answer: str) -> Dict[str, Any]:
    """Detect whether the chatbot refused or was unable to answer a question.

    Heuristic: Checks for standard refusal keywords and phrases.

    Limitations:
      - Keyword matching may produce false positives (e.g., when the answer
        mentions 'I do not know is a common phrase in English').
      - May produce false negatives if the LLM refuses in a nuanced, indirect,
        or highly polite manner not present in REFUSAL_PHRASES.

    Returns:
        Dict with 'is_refusal' (bool), 'matched_phrase' (str or None),
        and 'note' (str).
    """
    if not answer or not answer.strip():
        return {
            "is_refusal": True,
            "matched_phrase": "empty_response",
            "note": "Answer is empty or whitespace.",
        }

    lower_answer = answer.lower()
    for phrase in REFUSAL_PHRASES:
        if phrase in lower_answer:
            return {
                "is_refusal": True,
                "matched_phrase": phrase,
                "note": f"Matched refusal phrase: '{phrase}'",
            }

    return {
        "is_refusal": False,
        "matched_phrase": None,
        "note": "No common refusal pattern detected.",
    }


# ---------------------------------------------------------------------------
# Gemini Client & LLM Judge Setup
# ---------------------------------------------------------------------------
def init_gemini_client() -> Tuple[Any, str, bool]:
    """Initialize the Gemini client using google-genai.

    Never prints or logs the API key.

    Returns:
        Tuple of (client, model_name, is_mock_mode).
        If the API key is missing or is the default placeholder, client is None
        and is_mock_mode is True.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash").strip()

    # Check for missing or placeholder key
    if not api_key or api_key == "your_api_key_here":
        return None, model_name, True

    try:
        from google import genai

        client = genai.Client(api_key=api_key)
        return client, model_name, False
    except Exception as e:
        # Avoid logging the API key in any error message
        error_msg = str(e).replace(api_key, "[REDACTED]")
        print(f"[Warning] Failed to initialize Gemini client: {error_msg}")
        return None, model_name, True


def _call_gemini_with_fallback(client: Any, primary_model: str, prompt: str) -> str:
    """Call Gemini to generate content with JSON output and automatic model fallback.

    If primary_model is deprecated (404) or experiencing temporary spikes (503),
    automatically retries with compatible fallback models.
    """
    from google.genai import types

    candidate_models = [primary_model]
    for alt in ["gemini-3.5-flash", "gemini-3.8-flash", "gemini-3.5-flash-lite"]:
        if alt not in candidate_models:
            candidate_models.append(alt)

    last_error = None
    for model_name in candidate_models:
        for attempt in range(2):
            try:
                response = client.models.generate_content(
                    model=model_name,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        response_mime_type="application/json",
                        temperature=0.0,
                    ),
                )
                return response.text
            except Exception as e:
                last_error = e
                err_str = str(e)
                # Retry on 503 temporary overload
                if "503" in err_str or "UNAVAILABLE" in err_str:
                    time.sleep(1.0)
                    continue
                # If 404 Not Found, immediately break to try next fallback model
                break

    raise last_error


def _safe_parse_json(response_text: str) -> Optional[Dict[str, Any]]:
    """Parse JSON safely from model response, stripping markdown code blocks if present."""
    if not response_text:
        return None

    cleaned = response_text.strip()
    # Strip markdown code blocks like ```json ... ```
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        data = json.loads(cleaned)
        if isinstance(data, dict):
            return data
    except json.JSONDecodeError:
        pass

    # Try searching for first { ... } block
    match = re.search(r"\{.*\}", cleaned, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            if isinstance(data, dict):
                return data
        except json.JSONDecodeError:
            pass

    return None


# ---------------------------------------------------------------------------
# Metric 3: Groundedness (LLM Judge)
# ---------------------------------------------------------------------------
def evaluate_groundedness(
    client: Any,
    model: str,
    question: str,
    retrieved_docs: List[Any],
    answer: str,
) -> Dict[str, Any]:
    """Evaluate whether the chatbot's answer is supported by retrieved context.

    Returns a score between 0.0 and 1.0 along with reasoning.
    """
    # Build context string from retrieved docs
    context_chunks = []
    for idx, doc in enumerate(retrieved_docs, start=1):
        doc_id = extract_doc_id(doc)
        text = extract_doc_text(doc)
        context_chunks.append(f"[Document {idx} (ID: {doc_id})]\n{text}")
    context_str = "\n\n".join(context_chunks) if context_chunks else "No retrieved context."

    # If in mock mode (no valid API key), provide an offline heuristic score
    if client is None:
        return _mock_groundedness(context_str, answer)

    prompt = f"""You are an impartial evaluator assessing the GROUNDEDNESS of a RAG chatbot's response.
Groundedness measures whether claims in the answer are strictly supported by the retrieved context.

[QUESTION]
{question}

[RETRIEVED CONTEXT]
{context_str}

[CHATBOT ANSWER]
{answer}

INSTRUCTIONS:
1. Check every claim in the answer against the retrieved context.
2. If the answer explicitly refuses because information is missing from the context, and the context indeed lacks the information, assign a score of 1.0.
3. If the answer introduces unsupported facts (hallucinations), reduce the score proportional to the ungrounded claims.
4. Score between 0.0 (completely ungrounded / hallucinated) and 1.0 (fully grounded in context).
5. Output ONLY valid JSON in this exact schema:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<brief explanation of the score>"
}}
"""

    try:
        response_text = _call_gemini_with_fallback(client, model, prompt)
        parsed = _safe_parse_json(response_text)
        if parsed and "score" in parsed:
            score = float(parsed["score"])
            # Clamp between 0.0 and 1.0
            score = max(0.0, min(1.0, score))
            return {
                "score": round(score, 3),
                "reasoning": str(parsed.get("reasoning", "Evaluation completed.")),
            }
        else:
            return {
                "score": 0.5,
                "reasoning": "Failed to parse Gemini JSON output; defaulted to 0.5.",
            }
    except Exception as e:
        error_msg = str(e)
        api_key = os.getenv("GEMINI_API_KEY", "")
        if api_key:
            error_msg = error_msg.replace(api_key, "[REDACTED]")
        return {
            "score": 0.0,
            "reasoning": f"Gemini API error during groundedness evaluation: {error_msg}",
        }


# ---------------------------------------------------------------------------
# Metric 4: Correctness (LLM Judge vs Reference Answer)
# ---------------------------------------------------------------------------
def evaluate_correctness(
    client: Any,
    model: str,
    question: str,
    answer: str,
    reference_answer: Optional[str],
) -> Dict[str, Any]:
    """Evaluate chatbot answer against reference answer.

    Returns:
        Score between 0.0 and 1.0. If reference_answer is None or empty, returns score: None.
    """
    if reference_answer is None or not reference_answer.strip():
        return {
            "score": None,
            "reasoning": "No reference answer provided for comparison.",
        }

    # If in mock mode (no valid API key), provide an offline heuristic score
    if client is None:
        return _mock_correctness(answer, reference_answer)

    prompt = f"""You are an impartial evaluator assessing the CORRECTNESS of a chatbot's response.
Correctness measures how well the chatbot answer matches the factual details in the reference answer.

[QUESTION]
{question}

[REFERENCE ANSWER]
{reference_answer}

[CHATBOT ANSWER]
{answer}

INSTRUCTIONS:
1. Compare the chatbot answer to the reference answer.
2. A score of 1.0 means all factual points match the reference answer.
3. A score of 0.0 means the answer contradicts the reference answer or is completely incorrect.
4. Score between 0.0 and 1.0.
5. Output ONLY valid JSON in this exact schema:
{{
  "score": <float between 0.0 and 1.0>,
  "reasoning": "<brief explanation of the score>"
}}
"""

    try:
        response_text = _call_gemini_with_fallback(client, model, prompt)
        parsed = _safe_parse_json(response_text)
        if parsed and "score" in parsed:
            score = float(parsed["score"])
            score = max(0.0, min(1.0, score))
            return {
                "score": round(score, 3),
                "reasoning": str(parsed.get("reasoning", "Evaluation completed.")),
            }
        else:
            return {
                "score": 0.5,
                "reasoning": "Failed to parse Gemini JSON output; defaulted to 0.5.",
            }
    except Exception as e:
        error_msg = str(e)
        api_key = os.getenv("GEMINI_API_KEY", "")
        if api_key:
            error_msg = error_msg.replace(api_key, "[REDACTED]")
        return {
            "score": 0.0,
            "reasoning": f"Gemini API error during correctness evaluation: {error_msg}",
        }


# ---------------------------------------------------------------------------
# Offline / Simulation Fallbacks (Active when GEMINI_API_KEY is not yet configured)
# ---------------------------------------------------------------------------
def _mock_groundedness(context_str: str, answer: str) -> Dict[str, Any]:
    """Fallback simulator for groundedness when Gemini API key is missing."""
    refusal = detect_refusal(answer)
    if refusal["is_refusal"]:
        return {
            "score": 1.0,
            "reasoning": "[Simulated] Chatbot appropriately declined; refusal is supported when context is insufficient.",
        }
    # Simple overlap heuristic for simulation
    context_words = set(re.findall(r"\w+", context_str.lower()))
    answer_words = set(re.findall(r"\w+", answer.lower()))
    if not answer_words:
        return {"score": 0.0, "reasoning": "[Simulated] Answer is empty."}
    overlap = len(answer_words.intersection(context_words)) / len(answer_words)
    score = round(min(1.0, overlap * 1.5), 2)
    return {
        "score": score,
        "reasoning": f"[Simulated Judge] Set GEMINI_API_KEY in .env to use live Gemini scoring. Word overlap score: {score}.",
    }


def _mock_correctness(answer: str, reference_answer: str) -> Dict[str, Any]:
    """Fallback simulator for correctness when Gemini API key is missing."""
    refusal = detect_refusal(answer)
    ref_refusal = detect_refusal(reference_answer)
    if refusal["is_refusal"] and ref_refusal["is_refusal"]:
        return {
            "score": 1.0,
            "reasoning": "[Simulated] Both chatbot and reference answer are refusals.",
        }

    ans_words = set(re.findall(r"\w+", answer.lower()))
    ref_words = set(re.findall(r"\w+", reference_answer.lower()))
    if not ref_words:
        return {"score": 0.0, "reasoning": "[Simulated] Reference answer is empty."}
    jaccard = len(ans_words.intersection(ref_words)) / len(ans_words.union(ref_words))
    score = round(min(1.0, jaccard * 2.0), 2)
    return {
        "score": score,
        "reasoning": f"[Simulated Judge] Set GEMINI_API_KEY in .env to use live Gemini scoring. Overlap score: {score}.",
    }


# ---------------------------------------------------------------------------
# Full Single-Sample Evaluator
# ---------------------------------------------------------------------------
def evaluate_sample(
    sample: Dict[str, Any],
    client: Optional[Any] = None,
    model: str = "gemini-3.5-flash",
    k: int = 3,
) -> Dict[str, Any]:
    """Evaluate a single RAG sample.

    Sample schema:
      - question (str)
      - retrieved_docs (list of dicts or list of strings)
      - relevant_doc_ids (list of strings)
      - chatbot_answer (str)
      - reference_answer (optional str)
      - chatbot_latency_sec (optional float)
      - cost (optional float)
    """
    eval_start_time = time.time()

    question = sample.get("question", "")
    retrieved_docs = sample.get("retrieved_docs", [])
    relevant_doc_ids = sample.get("relevant_doc_ids", [])
    chatbot_answer = sample.get("chatbot_answer", "")
    reference_answer = sample.get("reference_answer", None)
    chatbot_latency = sample.get("chatbot_latency_sec", None)
    cost = sample.get("cost", None)

    # 1. Hit Rate@K
    hit_rate = calculate_hit_rate(retrieved_docs, relevant_doc_ids, k=k)

    # 2. MRR
    mrr = calculate_mrr(retrieved_docs, relevant_doc_ids)

    # 5. Refusal Detection
    refusal_result = detect_refusal(chatbot_answer)

    # 3. Groundedness (LLM judge)
    groundedness_result = evaluate_groundedness(
        client=client,
        model=model,
        question=question,
        retrieved_docs=retrieved_docs,
        answer=chatbot_answer,
    )

    # 4. Correctness (LLM judge vs reference answer)
    correctness_result = evaluate_correctness(
        client=client,
        model=model,
        question=question,
        answer=chatbot_answer,
        reference_answer=reference_answer,
    )

    eval_latency = round(time.time() - eval_start_time, 3)

    return {
        "question": question,
        "chatbot_answer": chatbot_answer,
        "reference_answer": reference_answer,
        "retrieval": {
            "hit_rate_at_k": hit_rate,
            "k": k,
            "mrr": mrr,
            "retrieved_doc_ids": [extract_doc_id(d) for d in retrieved_docs],
            "relevant_doc_ids": relevant_doc_ids,
        },
        "quality": {
            "groundedness": groundedness_result["score"],
            "groundedness_reasoning": groundedness_result["reasoning"],
            "correctness": correctness_result["score"],
            "correctness_reasoning": correctness_result["reasoning"],
        },
        "refusal": refusal_result,
        "operational": {
            "chatbot_latency_sec": chatbot_latency,
            "eval_latency_sec": eval_latency,
            "cost_usd": cost,
        },
    }


# ---------------------------------------------------------------------------
# Metric 8: Summary Aggregator
# ---------------------------------------------------------------------------
def calculate_summary(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Calculate average metrics across all evaluated questions."""
    total_samples = len(results)
    if total_samples == 0:
        return {"total_questions": 0}

    hit_rates = [r["retrieval"]["hit_rate_at_k"] for r in results]
    mrrs = [r["retrieval"]["mrr"] for r in results]

    groundedness_scores = [
        r["quality"]["groundedness"]
        for r in results
        if r["quality"]["groundedness"] is not None
    ]
    correctness_scores = [
        r["quality"]["correctness"]
        for r in results
        if r["quality"]["correctness"] is not None
    ]

    refusal_count = sum(1 for r in results if r["refusal"]["is_refusal"])

    chatbot_latencies = [
        r["operational"]["chatbot_latency_sec"]
        for r in results
        if r["operational"]["chatbot_latency_sec"] is not None
    ]
    eval_latencies = [
        r["operational"]["eval_latency_sec"]
        for r in results
        if r["operational"]["eval_latency_sec"] is not None
    ]
    costs = [
        r["operational"]["cost_usd"]
        for r in results
        if r["operational"]["cost_usd"] is not None
    ]

    avg = lambda lst: round(sum(lst) / len(lst), 4) if lst else None

    return {
        "total_questions": total_samples,
        "avg_hit_rate_at_k": avg(hit_rates),
        "avg_mrr": avg(mrrs),
        "avg_groundedness": avg(groundedness_scores),
        "avg_correctness": avg(correctness_scores),
        "refusal_count": refusal_count,
        "refusal_rate": round(refusal_count / total_samples, 4),
        "avg_chatbot_latency_sec": avg(chatbot_latencies),
        "avg_eval_latency_sec": avg(eval_latencies),
        "total_cost_usd": round(sum(costs), 6) if costs else None,
        "avg_cost_usd": avg(costs),
    }


def print_detailed_result(result: Dict[str, Any], index: int) -> None:
    """Print readable per-question evaluation metrics."""
    print("=" * 70)
    print(f"QUESTION #{index}: {result['question']}")
    print("-" * 70)
    print(f"Answer: {result['chatbot_answer']}")
    if result["reference_answer"]:
        print(f"Reference Answer: {result['reference_answer']}")
    else:
        print("Reference Answer: [None provided]")

    ret = result["retrieval"]
    print(f"\n[Retrieval Metrics]")
    print(f"  • Hit Rate@{ret['k']}: {ret['hit_rate_at_k']}")
    print(f"  • MRR:         {ret['mrr']:.4f}")
    print(f"  • Retrieved:   {ret['retrieved_doc_ids']}")
    print(f"  • Relevant:    {ret['relevant_doc_ids']}")

    qual = result["quality"]
    print(f"\n[Answer Quality (Gemini Judge)]")
    print(f"  • Groundedness: {qual['groundedness']}")
    print(f"    Reasoning:    {qual['groundedness_reasoning']}")
    corr_display = (
        f"{qual['correctness']}" if qual["correctness"] is not None else "null"
    )
    print(f"  • Correctness:  {corr_display}")
    print(f"    Reasoning:    {qual['correctness_reasoning']}")

    ref = result["refusal"]
    print(f"\n[Refusal Detection]")
    print(f"  • Is Refusal:   {ref['is_refusal']}")
    print(f"  • Detail:       {ref['note']}")

    ops = result["operational"]
    cb_lat = (
        f"{ops['chatbot_latency_sec']}s"
        if ops["chatbot_latency_sec"] is not None
        else "N/A"
    )
    cost_disp = f"${ops['cost_usd']:.5f}" if ops["cost_usd"] is not None else "N/A"
    print(f"\n[Latency & Cost]")
    print(f"  • Chatbot Response Latency: {cb_lat}")
    print(f"  • Evaluation Latency:       {ops['eval_latency_sec']}s")
    print(f"  • Cost (manual input):      {cost_disp}")
    print("=" * 70)


def print_summary(summary: Dict[str, Any]) -> None:
    """Print a clean summary of evaluation metrics across questions."""
    print("\n" + "#" * 70)
    print("               EVALUATION SUMMARY REPORT")
    print("#" * 70)
    print(f"Total Questions Evaluated:  {summary['total_questions']}")
    print("-" * 70)

    hr = summary.get("avg_hit_rate_at_k")
    print(f"Average Hit Rate@K:         {f'{hr:.4f}' if hr is not None else 'N/A'}")

    mrr = summary.get("avg_mrr")
    print(f"Average MRR:                {f'{mrr:.4f}' if mrr is not None else 'N/A'}")

    gnd = summary.get("avg_groundedness")
    print(f"Average Groundedness:       {f'{gnd:.4f}' if gnd is not None else 'N/A'}")

    cor = summary.get("avg_correctness")
    print(f"Average Correctness:        {f'{cor:.4f}' if cor is not None else 'N/A'}")

    ref_rate = summary.get("refusal_rate", 0.0)
    ref_count = summary.get("refusal_count", 0)
    print(
        f"Refusal Rate:               {ref_rate * 100:.1f}% ({ref_count}/{summary['total_questions']})"
    )

    cb_lat = summary.get("avg_chatbot_latency_sec")
    print(
        f"Avg Chatbot Response Time:  {f'{cb_lat:.3f}s' if cb_lat is not None else 'N/A'}"
    )

    ev_lat = summary.get("avg_eval_latency_sec")
    print(
        f"Avg Evaluation Time:        {f'{ev_lat:.3f}s' if ev_lat is not None else 'N/A'}"
    )

    tot_cost = summary.get("total_cost_usd")
    print(
        f"Total Cost:                 {f'${tot_cost:.5f}' if tot_cost is not None else 'N/A'}"
    )

    avg_cost = summary.get("avg_cost_usd")
    print(
        f"Avg Cost per Question:      {f'${avg_cost:.5f}' if avg_cost is not None else 'N/A'}"
    )
    print("#" * 70 + "\n")


def save_results_to_json(
    results: List[Dict[str, Any]],
    summary: Dict[str, Any],
    filepath: str = "eval_results.json",
) -> None:
    """Save detailed evaluation results and summary to a JSON file."""
    output = {
        "summary": summary,
        "detailed_results": results,
    }
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    print(f"Evaluation results successfully saved to: {filepath}")
