"""Step 7: Grounded answer generation with citation and threshold refusal."""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass

from config import (
    LLM_API_KEY_ENV_VAR,
    LLM_MODEL,
    LLM_PROVIDER,
    LLM_TEMPERATURE,
    LLM_TIMEOUT_SECONDS,
    REFUSAL_MESSAGE,
    REFUSAL_SIMILARITY_THRESHOLD,
)
from retrieve import RetrievedChunk


@dataclass
class GenerationResult:
    """Output of grounded answer generation or refusal."""

    answer: str
    sources: list[str]
    refused: bool
    top_score: float
    threshold: float


def get_llm_api_key() -> str:
    """Read the LLM API key from the environment (never hardcoded)."""
    return os.environ.get(LLM_API_KEY_ENV_VAR, "").strip()


def is_llm_configured() -> bool:
    """Return True only when an LLM provider, model, and API key are all set."""
    provider = LLM_PROVIDER.strip().lower()
    return bool(
        provider
        and provider != "none"
        and not provider.startswith("<")
        and LLM_MODEL.strip()
        and not LLM_MODEL.strip().startswith("<")
        and get_llm_api_key()
    )


def get_llm_display_label() -> str:
    """Human-readable label for Step 0 terminal output."""
    if is_llm_configured():
        return f"{LLM_PROVIDER} ({LLM_MODEL})"
    return "none (best passage returned as the answer)"


def call_llm(system_prompt: str, user_prompt: str) -> str:
    """Invoke the configured LLM provider via standard HTTPS JSON APIs."""
    provider = LLM_PROVIDER.strip().lower()
    model = LLM_MODEL.strip()
    api_key = get_llm_api_key()

    if provider in ("openai", "groq", "together", "openrouter"):
        base_urls = {
            "openai": "https://api.openai.com/v1/chat/completions",
            "groq": "https://api.groq.com/openai/v1/chat/completions",
            "together": "https://api.together.xyz/v1/chat/completions",
            "openrouter": "https://openrouter.ai/api/v1/chat/completions",
        }
        payload = {
            "model": model,
            "temperature": LLM_TEMPERATURE,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }
        data = _post_json(base_urls[provider], payload, headers)
        return str(data["choices"][0]["message"]["content"]).strip()

    if provider in ("gemini", "google"):
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{model}:generateContent?key={api_key}"
        )
        payload = {
            "system_instruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"parts": [{"text": user_prompt}]}],
            "generationConfig": {"temperature": LLM_TEMPERATURE},
        }
        headers = {"Content-Type": "application/json"}
        data = _post_json(url, payload, headers)
        return str(data["candidates"][0]["content"]["parts"][0]["text"]).strip()

    if provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        payload = {
            "model": model,
            "max_tokens": 512,
            "temperature": LLM_TEMPERATURE,
            "system": system_prompt,
            "messages": [{"role": "user", "content": user_prompt}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
        }
        data = _post_json(url, payload, headers)
        return str(data["content"][0]["text"]).strip()

    raise ValueError(
        f"Unsupported LLM_PROVIDER '{LLM_PROVIDER}'. "
        "Supported providers: openai, gemini, anthropic, groq, together, openrouter, none."
    )


def _post_json(url: str, payload: dict, headers: dict[str, str]) -> dict:
    """Send a JSON POST request and return parsed JSON response."""
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=LLM_TIMEOUT_SECONDS) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"LLM API HTTP {exc.code}: {body}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"LLM API network error: {exc.reason}") from exc


def generate_answer(
    question: str,
    retrieved: list[RetrievedChunk],
    threshold: float = REFUSAL_SIMILARITY_THRESHOLD,
) -> GenerationResult:
    """Generate a grounded answer with [page N] citation, or refuse if unsupported."""
    sources = [c.chunk_id for c in retrieved]
    top_score = max((c.dense_similarity for c in retrieved), default=0.0)

    if not retrieved or top_score < threshold:
        return GenerationResult(
            answer=REFUSAL_MESSAGE,
            sources=sources,
            refused=True,
            top_score=top_score,
            threshold=threshold,
        )

    if not is_llm_configured():
        best = retrieved[0]
        answer = f"{best.text} [page {best.page}]"
        return GenerationResult(
            answer=answer,
            sources=sources,
            refused=False,
            top_score=top_score,
            threshold=threshold,
        )

    context_blocks = "\n\n".join(
        f"[{c.chunk_id} | page {c.page}]\n{c.text}" for c in retrieved
    )
    system_prompt = (
        "You are a strict document QA assistant. Answer the question ONLY using the "
        "provided context passages. Do not use any external knowledge. "
        "Always cite the supporting page number inline as [page N] (e.g. [page 2]). "
        f'If the context does not support answering the question, reply with EXACTLY: "{REFUSAL_MESSAGE}"'
    )
    user_prompt = (
        f"Context:\n{context_blocks}\n\n"
        f"Question: {question}\n\n"
        "Answer concisely from the context with [page N] citation:"
    )

    try:
        raw_answer = call_llm(system_prompt, user_prompt)
    except Exception as exc:
        print(f"[WARNING] LLM call failed ({exc}); falling back to best passage.")
        best = retrieved[0]
        return GenerationResult(
            answer=f"{best.text} [page {best.page}]",
            sources=sources,
            refused=False,
            top_score=top_score,
            threshold=threshold,
        )

    normalized_lower = raw_answer.strip().lower()
    if (
        REFUSAL_MESSAGE.lower() in normalized_lower
        or normalized_lower.startswith("i could not find")
        or normalized_lower.startswith("i couldn't find")
    ):
        return GenerationResult(
            answer=REFUSAL_MESSAGE,
            sources=sources,
            refused=True,
            top_score=top_score,
            threshold=threshold,
        )

    # Ensure citation format [page N] is present
    if not re.search(r"\[page\s+\d+\]", raw_answer, re.IGNORECASE):
        raw_answer = f"{raw_answer} [page {retrieved[0].page}]"

    return GenerationResult(
        answer=raw_answer,
        sources=sources,
        refused=False,
        top_score=top_score,
        threshold=threshold,
    )
