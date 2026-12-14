"""Document-grounded RAG pipeline for the TitanCloud SRE Incident Runbook."""

from __future__ import annotations

import logging
import os
import re
import time
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, TypeVar

import chromadb
import httpx
import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai import errors, types

PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_PDF_PATH = PROJECT_ROOT / "sample pdf" / "titancloud_sre_incident_runbook_50p.pdf"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "chroma_db"
COLLECTION_NAME = "titancloud_runbook"

NOT_FOUND_TEXT = "[not found]"
SYSTEM_INSTRUCTION = (
    "You are a strict document-grounded assistant. Answer ONLY using the provided context. "
    "Do not use outside knowledge or assumptions. Quote numbers, percentages, thresholds, "
    "time limits and error codes exactly as written. Give a short, direct answer. "
    "If the context does not contain the answer, reply with exactly: [not found] and nothing else."
)

REFUSAL_PHRASES = (
    "[not found]",
    "not mentioned",
    "does not contain",
    "doesn't contain",
    "do not contain",
    "i cannot",
    "i can't",
    "no information",
    "not provided",
    "not stated",
    "not specified",
    "unable to answer",
    "cannot be determined",
    "no mention",
    "not present in the",
    "not included in the",
)

STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "before", "between", "by", "can",
    "could", "current", "did", "do", "does", "during", "each", "for", "from",
    "had", "has", "have", "how", "if", "in", "into", "is", "it", "its", "many",
    "may", "much", "of", "on", "or", "per", "should", "such", "than", "that",
    "the", "their", "them", "then", "there", "these", "they", "this", "those",
    "to", "under", "was", "were", "what", "when", "where", "which", "who",
    "will", "with", "would",
}

PLACEHOLDER_KEYS = {"", "your_key_here", "your_api_key", "replace_me", "<your_key>"}
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
EMBED_BATCH_SIZE = 80
EMBED_BATCH_SLEEP_SEC = 0.5

T = TypeVar("T")
_MODEL_FALLBACK_CACHE: dict[tuple[str, str], str] = {}

logger = logging.getLogger("titancloud_rag")
if not logger.handlers:
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)


@dataclass(frozen=True)
class Settings:
    """Runtime configuration loaded from .env with safe defaults."""

    pdf_path: Path
    chroma_dir: Path
    collection_name: str
    llm_model: str
    embedding_model: str
    chunk_size: int
    chunk_overlap: int
    top_k: int
    distance_threshold: float


def load_settings() -> Settings:
    """Load environment configuration from .env."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    return Settings(
        pdf_path=DEFAULT_PDF_PATH,
        chroma_dir=DEFAULT_CHROMA_DIR,
        collection_name=COLLECTION_NAME,
        llm_model=os.getenv("LLM_MODEL", "gemini-2.5-flash").strip() or "gemini-2.5-flash",
        embedding_model=os.getenv("EMBEDDING_MODEL", "gemini-embedding-001").strip()
        or "gemini-embedding-001",
        chunk_size=int(os.getenv("CHUNK_SIZE", "900")),
        chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "180")),
        top_k=int(os.getenv("TOP_K", "5")),
        distance_threshold=float(os.getenv("DISTANCE_THRESHOLD", "0.30")),
    )


def get_gemini_client() -> genai.Client:
    """Validate GEMINI_API_KEY and return a configured google-genai Client."""
    load_dotenv(dotenv_path=PROJECT_ROOT / ".env", override=False)
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if api_key.lower() in PLACEHOLDER_KEYS:
        raise RuntimeError(
            "GEMINI_API_KEY is missing or still a placeholder in .env. "
            "Please add your Gemini API key (from https://aistudio.google.com/apikey) "
            "to GEMINI_API_KEY in .env and re-run."
        )
    return genai.Client(api_key=api_key)


def _normalize_page_text(raw_text: str) -> str:
    """Normalize horizontal whitespace while preserving line breaks, numbers, and codes."""
    text = raw_text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in text.split("\n")]
    joined = "\n".join(lines)
    joined = re.sub(r"\n{3,}", "\n\n", joined)
    return joined.strip()


def load_pdf_pages(pdf_path: Path) -> list[dict[str, Any]]:
    """Extract normalized text page-by-page (1-based) from the PDF."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"Knowledge source PDF not found: {pdf_path}")

    pages: list[dict[str, Any]] = []
    total_chars = 0

    with pymupdf.open(str(pdf_path)) as doc:
        for page_num, page in enumerate(doc, start=1):
            cleaned = _normalize_page_text(page.get_text("text"))
            if not cleaned:
                warnings.warn(f"Page {page_num} of {pdf_path.name} has no extractable text.", stacklevel=2)
                logger.warning("Page %d has no extractable text.", page_num)
            total_chars += len(cleaned)
            pages.append(
                {
                    "page": page_num,
                    "text": cleaned,
                    "source": pdf_path.name,
                }
            )

    print(
        f"PDF ingestion: extracted {len(pages)} pages and {total_chars} characters "
        f"from {pdf_path.name}."
    )
    return pages


def _find_split_end(text: str, start: int, target_end: int) -> int:
    """Find a clean paragraph, line, sentence, or word split point before target_end."""
    min_end = start + max(1, (target_end - start) // 2)
    window = text[min_end:target_end]

    for sep in ("\n\n", "\n"):
        idx = window.rfind(sep)
        if idx != -1:
            return min_end + idx + len(sep)

    sentence_matches = list(re.finditer(r"[.!?](?:\s+|$)", window))
    if sentence_matches:
        return min_end + sentence_matches[-1].end()

    space_idx = window.rfind(" ")
    if space_idx != -1:
        return min_end + space_idx + 1

    return target_end


def _find_overlap_start(text: str, prev_start: int, end: int, overlap: int) -> int:
    """Compute the next chunk start aligned to a line/sentence boundary with guaranteed progress."""
    raw_next = max(prev_start + 1, end - overlap)
    if raw_next >= end:
        return end

    # Search near raw_next (slightly backward first to preserve full lines/bullets, then forward).
    back_floor = max(prev_start + 1, raw_next - min(120, overlap // 2))
    fwd_ceil = min(end, raw_next + 80)

    back_window = text[back_floor:raw_next]
    for sep in ("\n\n", "\n"):
        idx = back_window.rfind(sep)
        if idx != -1:
            candidate = back_floor + idx + len(sep)
            if prev_start < candidate < end:
                return candidate

    fwd_window = text[raw_next:fwd_ceil]
    for pattern in (r"\n\n", r"\n", r"[.!?]\s+", r"\s+"):
        match = re.search(pattern, fwd_window)
        if match:
            candidate = raw_next + match.end()
            if prev_start < candidate < end:
                return candidate

    return raw_next


def chunk_pages(
    pages: list[dict[str, Any]],
    chunk_size: int = 900,
    chunk_overlap: int = 180,
) -> list[dict[str, Any]]:
    """Split pages into overlapping chunks without ever crossing page boundaries."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("chunk_overlap must be >= 0 and < chunk_size.")

    chunks: list[dict[str, Any]] = []
    for page_info in pages:
        page_num: int = page_info["page"]
        source: str = page_info["source"]
        text: str = page_info["text"]
        if not text:
            continue

        start = 0
        chunk_idx = 1
        text_len = len(text)

        while start < text_len:
            target_end = min(start + chunk_size, text_len)
            end = text_len if target_end == text_len else _find_split_end(text, start, target_end)
            chunk_text = text[start:end].strip()

            if chunk_text:
                chunks.append(
                    {
                        "chunk_id": f"p{page_num}_c{chunk_idx}",
                        "page": page_num,
                        "source": source,
                        "text": chunk_text,
                    }
                )
                chunk_idx += 1

            if end >= text_len:
                break
            start = _find_overlap_start(text, start, end, chunk_overlap)

    return chunks


def _is_model_rejected(exc: Exception) -> bool:
    if not isinstance(exc, errors.APIError):
        return False
    msg = str(exc).lower()
    return exc.code in (400, 404) or any(
        hint in msg for hint in ("not found", "not supported", "invalid model", "unknown model")
    )


def _is_auth_error(exc: Exception) -> bool:
    if not isinstance(exc, errors.APIError):
        return False
    msg = str(exc).lower()
    return exc.code in (401, 403) or "api_key" in msg or "permission" in msg or "unauthenticated" in msg


def _extract_retry_delay(exc: Exception, attempt: int) -> float:
    """Use server-suggested retry delay when present, otherwise exponential backoff."""
    match = re.search(r"retry in (\d+(?:\.\d+)?)s", str(exc), re.IGNORECASE)
    if match:
        suggested = float(match.group(1)) + 1.5
        return min(max(suggested, 1.5), 70.0)
    return min(2.0 * (2**attempt), 60.0)


def _call_with_retry(fn: Callable[[], T], action_name: str, max_retries: int = 5) -> T:
    """Execute a Gemini API call with exponential backoff on 429/5xx and transient network errors."""
    last_exc: Exception | None = None
    for attempt in range(max_retries):
        try:
            return fn()
        except errors.APIError as exc:
            last_exc = exc
            if _is_auth_error(exc):
                raise RuntimeError(
                    f"Gemini authentication failed during {action_name}. "
                    "Please verify GEMINI_API_KEY in .env."
                ) from exc
            if _is_model_rejected(exc):
                raise
            if exc.code in RETRYABLE_STATUS_CODES and attempt < max_retries - 1:
                delay = _extract_retry_delay(exc, attempt)
                logger.warning(
                    "Gemini %s hit HTTP %s; retrying in %.1fs (attempt %d/%d).",
                    action_name,
                    exc.code,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
                continue
            raise RuntimeError(f"Gemini API error during {action_name} (code={exc.code}): {exc.message}") from exc
        except (ConnectionError, TimeoutError, OSError, httpx.HTTPError) as exc:
            last_exc = exc
            if attempt < max_retries - 1:
                delay = min(2.0 * (2**attempt), 60.0)
                logger.warning(
                    "Network error during %s (%s); retrying in %.1fs (attempt %d/%d).",
                    action_name,
                    type(exc).__name__,
                    delay,
                    attempt + 1,
                    max_retries,
                )
                time.sleep(delay)
                continue
            raise RuntimeError(f"Network failure during {action_name}: {exc}") from exc

    raise RuntimeError(f"Failed {action_name} after {max_retries} attempts: {last_exc}")


def _strip_model_prefix(model_name: str) -> str:
    return model_name.removeprefix("models/")


def _select_fallback_model(client: genai.Client, kind: str, rejected_model: str) -> str:
    """Inspect client.models.list() to pick an available embedding or flash model."""
    cache_key = (kind, rejected_model)
    if cache_key in _MODEL_FALLBACK_CACHE:
        return _MODEL_FALLBACK_CACHE[cache_key]

    models = list(_call_with_retry(lambda: list(client.models.list()), "models.list"))

    if kind == "embedding":
        candidates = [
            _strip_model_prefix(m.name)
            for m in models
            if m.name
            and (
                "embedContent" in (m.supported_actions or [])
                or "embedding" in m.name.lower()
            )
        ]
    else:
        candidates = [
            _strip_model_prefix(m.name)
            for m in models
            if m.name
            and "generateContent" in (m.supported_actions or [])
            and "flash" in m.name.lower()
        ]
        candidates.sort(key=lambda n: ("lite" in n.lower(), n), reverse=False)
        non_lite = [c for c in candidates if "lite" not in c.lower() and "image" not in c.lower()]
        if non_lite:
            candidates = non_lite

    candidates = [c for c in candidates if c != rejected_model]
    if not candidates:
        raise RuntimeError(
            f"Configured {kind} model '{rejected_model}' was rejected, and no suitable fallback "
            f"model was found via client.models.list()."
        )

    chosen = candidates[0]
    _MODEL_FALLBACK_CACHE[cache_key] = chosen
    logger.warning(
        "Configured %s model '%s' was rejected. Selected available model '%s' from client.models.list().",
        kind,
        rejected_model,
        chosen,
    )
    return chosen


def embed_texts(
    client: genai.Client,
    texts: list[str],
    model: str,
    task_type: str,
) -> tuple[list[list[float]], str]:
    """Embed texts in batches (<=100) using Gemini embeddings with retry and model fallback."""
    if not texts:
        return [], model

    active_model = _MODEL_FALLBACK_CACHE.get(("embedding", model), model)
    all_embeddings: list[list[float]] = []

    for start in range(0, len(texts), EMBED_BATCH_SIZE):
        batch = texts[start : start + EMBED_BATCH_SIZE]

        def _do_embed() -> Any:
            return client.models.embed_content(
                model=active_model,
                contents=batch,
                config=types.EmbedContentConfig(task_type=task_type),
            )

        try:
            response = _call_with_retry(_do_embed, f"embed_content ({task_type})")
        except errors.APIError as exc:
            if _is_model_rejected(exc):
                active_model = _select_fallback_model(client, "embedding", active_model)
                response = _call_with_retry(
                    lambda: client.models.embed_content(
                        model=active_model,
                        contents=batch,
                        config=types.EmbedContentConfig(task_type=task_type),
                    ),
                    f"embed_content ({task_type})",
                )
            else:
                raise

        all_embeddings.extend(list(emb.values) for emb in response.embeddings)
        if start + EMBED_BATCH_SIZE < len(texts):
            time.sleep(EMBED_BATCH_SLEEP_SEC)

    return all_embeddings, active_model


def _get_chroma_client(chroma_dir: Path) -> chromadb.ClientAPI:
    chroma_dir.mkdir(parents=True, exist_ok=True)
    return chromadb.PersistentClient(path=str(chroma_dir))


def get_or_build_collection(
    settings: Settings | None = None,
    rebuild: bool = False,
) -> chromadb.Collection:
    """Load existing persistent ChromaDB collection or ingest, embed, and store chunks."""
    cfg = settings or load_settings()
    chroma_client = _get_chroma_client(cfg.chroma_dir)

    if rebuild:
        try:
            chroma_client.delete_collection(name=cfg.collection_name)
            logger.info("Deleted existing collection '%s' for rebuild.", cfg.collection_name)
        except Exception:
            pass
    else:
        existing_names = {c.name for c in chroma_client.list_collections()}
        if cfg.collection_name in existing_names:
            collection = chroma_client.get_collection(
                name=cfg.collection_name,
                embedding_function=None,
            )
            count = collection.count()
            if count > 0:
                logger.info("Loaded existing collection with %d chunks", count)
                return collection

    # Collection is absent, empty, or rebuild was requested: embed and persist.
    gemini_client = get_gemini_client()
    pages = load_pdf_pages(cfg.pdf_path)
    chunks = chunk_pages(pages, chunk_size=cfg.chunk_size, chunk_overlap=cfg.chunk_overlap)
    if not chunks:
        raise RuntimeError("No chunks produced from the PDF; aborting ingestion.")

    texts = [c["text"] for c in chunks]
    embeddings, used_model = embed_texts(
        gemini_client,
        texts,
        model=cfg.embedding_model,
        task_type="RETRIEVAL_DOCUMENT",
    )
    logger.info("Embedded %d chunks with model '%s'.", len(chunks), used_model)

    collection = chroma_client.get_or_create_collection(
        name=cfg.collection_name,
        metadata={"hnsw:space": "cosine"},
        embedding_function=None,
    )

    ids = [c["chunk_id"] for c in chunks]
    metadatas = [
        {"chunk_id": c["chunk_id"], "page": c["page"], "source": c["source"]}
        for c in chunks
    ]
    collection.add(
        ids=ids,
        documents=texts,
        embeddings=embeddings,
        metadatas=metadatas,
    )
    logger.info("Persisted %d chunks to ChromaDB at %s.", collection.count(), cfg.chroma_dir)
    return collection


def _extract_keywords(text: str) -> set[str]:
    """Extract normalized meaningful tokens (keeping error codes, numbers, and domain terms)."""
    raw_tokens = re.findall(r"[a-z0-9]+(?:[._-][a-z0-9]+)*", text.lower())
    keywords: set[str] = set()
    for tok in raw_tokens:
        cleaned = tok.strip("._-")
        if not cleaned or cleaned in STOPWORDS or len(cleaned) <= 1:
            continue
        keywords.add(cleaned)
        # Also index sub-parts of hyphenated/underscored terms (e.g. service-credit -> service, credit)
        if "-" in cleaned or "_" in cleaned:
            for part in re.split(r"[-_]", cleaned):
                if part and part not in STOPWORDS and len(part) > 1:
                    keywords.add(part)
    return keywords


def _tokens_match(q_tok: str, c_tokens: set[str]) -> bool:
    """Match exact tokens or simple singular/plural stems."""
    if q_tok in c_tokens:
        return True
    if len(q_tok) >= 4:
        stem = q_tok.rstrip("s")
        for ct in c_tokens:
            if ct.rstrip("s") == stem:
                return True
    return False


def has_keyword_overlap(question: str, chunks: list[dict[str, Any]]) -> bool:
    """Safety check verifying at least one retrieved chunk shares meaningful keywords with question."""
    non_discriminating = {"titancloud", "company", "issued", "approved"}
    q_keywords = _extract_keywords(question) - non_discriminating
    if not q_keywords:
        return bool(chunks)

    for chunk in chunks:
        c_keywords = _extract_keywords(chunk["text"])
        if any(_tokens_match(qt, c_keywords) for qt in q_keywords):
            return True
    return False


def retrieve_chunks(
    question: str,
    collection: chromadb.Collection,
    gemini_client: genai.Client,
    settings: Settings,
) -> dict[str, Any]:
    """Embed question, query ChromaDB, and apply distance threshold + keyword overlap check."""
    q_embeddings, _ = embed_texts(
        gemini_client,
        [question],
        model=settings.embedding_model,
        task_type="RETRIEVAL_QUERY",
    )
    raw = collection.query(
        query_embeddings=q_embeddings,
        n_results=settings.top_k,
        include=["documents", "metadatas", "distances"],
    )

    docs = (raw.get("documents") or [[]])[0]
    metas = (raw.get("metadatas") or [[]])[0]
    dists = (raw.get("distances") or [[]])[0]

    all_hits: list[dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        meta = meta or {}
        all_hits.append(
            {
                "chunk_id": str(meta.get("chunk_id", "")),
                "page": int(meta.get("page", 0)),
                "distance": float(dist),
                "text": doc,
                "passed_threshold": float(dist) <= settings.distance_threshold,
            }
        )

    threshold_hits = [h for h in all_hits if h["passed_threshold"]]
    keyword_ok = bool(threshold_hits) and has_keyword_overlap(question, threshold_hits)
    usable_hits = threshold_hits if keyword_ok else []

    return {
        "all_hits": all_hits,
        "usable_hits": usable_hits,
        "keyword_ok": keyword_ok,
    }


def _build_generation_contents(question: str, chunks: list[dict[str, Any]]) -> list[types.Content]:
    """Build few-shot + grounded-context prompt contents for Gemini."""
    context_blocks = "\n\n".join(
        f"[chunk_id: {c['chunk_id']} | page: {c['page']}]\n{c['text']}"
        for c in chunks
    )

    few_shot_user = (
        "Context:\n"
        "[chunk_id: p3_c1 | page: 3]\n"
        "Routine PostgreSQL WAL snapshots run every 6 hours and are retained for 30 days.\n\n"
        "Question: What is the CEO's annual compensation?\n\n"
        "If the context contains the answer, give a short direct answer and end with a new line "
        "'SOURCES: <comma-separated chunk_ids>'. Otherwise reply with exactly: [not found]"
    )
    few_shot_model = NOT_FOUND_TEXT

    actual_user = (
        f"Context:\n{context_blocks}\n\n"
        f"Question: {question}\n\n"
        "If the context contains the answer, give a short direct answer quoting numbers, "
        "percentages, thresholds, time limits, and error codes exactly as written, and end with "
        "a final line 'SOURCES: <comma-separated chunk_id(s) that directly support the answer>'. "
        "If the context does not contain the answer, reply with exactly: [not found]"
    )

    return [
        types.Content(role="user", parts=[types.Part.from_text(text=few_shot_user)]),
        types.Content(role="model", parts=[types.Part.from_text(text=few_shot_model)]),
        types.Content(role="user", parts=[types.Part.from_text(text=actual_user)]),
    ]


def _is_not_found_output(text: str) -> bool:
    lowered = text.strip().lower()
    if not lowered:
        return True
    return any(phrase in lowered for phrase in REFUSAL_PHRASES)


def _parse_model_response(
    raw_text: str,
    usable_hits: list[dict[str, Any]],
) -> dict[str, Any]:
    """Parse answer + supporting chunk_ids, enforcing strict [not found] handling."""
    stripped = raw_text.strip()
    if _is_not_found_output(stripped):
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    valid_ids = [h["chunk_id"] for h in usable_hits]
    valid_id_set = set(valid_ids)
    cited_ids: list[str] = []

    sources_match = re.search(r"(?im)^SOURCES:\s*(.+)$", stripped)
    answer_text = stripped
    if sources_match:
        raw_sources = sources_match.group(1)
        for token in re.split(r"[\s,]+", raw_sources.strip()):
            cleaned = token.strip("[]().,;:\"'`")
            if cleaned in valid_id_set and cleaned not in cited_ids:
                cited_ids.append(cleaned)
        answer_text = re.sub(r"(?im)^SOURCES:\s*.+$", "", stripped).strip()

    if _is_not_found_output(answer_text):
        return {"answer": NOT_FOUND_TEXT, "sources": []}

    if not cited_ids and usable_hits:
        # Fallback: pick only chunks that overlap with numbers/codes/words in the answer, else top chunk.
        ans_tokens = _extract_keywords(answer_text)
        matching = [
            h["chunk_id"]
            for h in usable_hits
            if len(ans_tokens & _extract_keywords(h["text"])) >= 2
        ]
        cited_ids = matching[:2] if matching else [usable_hits[0]["chunk_id"]]

    return {"answer": answer_text, "sources": cited_ids}


def _generate_answer(
    client: genai.Client,
    question: str,
    usable_hits: list[dict[str, Any]],
    model: str,
) -> tuple[dict[str, Any], str]:
    """Call Gemini with temperature=0 and strict document-grounded system instruction."""
    contents = _build_generation_contents(question, usable_hits)
    config = types.GenerateContentConfig(
        system_instruction=SYSTEM_INSTRUCTION,
        temperature=0.0,
    )
    active_model = _MODEL_FALLBACK_CACHE.get(("LLM", model), model)

    try:
        response = _call_with_retry(
            lambda: client.models.generate_content(
                model=active_model,
                contents=contents,
                config=config,
            ),
            "generate_content",
        )
    except errors.APIError as exc:
        if _is_model_rejected(exc):
            active_model = _select_fallback_model(client, "LLM", active_model)
            response = _call_with_retry(
                lambda: client.models.generate_content(
                    model=active_model,
                    contents=contents,
                    config=config,
                ),
                "generate_content",
            )
        else:
            raise

    raw_text = (response.text or "").strip()
    return _parse_model_response(raw_text, usable_hits), active_model


def answer_with_details(
    question: str,
    collection: chromadb.Collection | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Run full RAG pipeline and return answer, sources, and retrieved chunk diagnostics."""
    cfg = settings or load_settings()
    gemini_client = get_gemini_client()
    active_collection = collection or get_or_build_collection(settings=cfg, rebuild=False)

    retrieval = retrieve_chunks(question, active_collection, gemini_client, cfg)
    usable_hits = retrieval["usable_hits"]

    if not usable_hits:
        return {
            "answer": NOT_FOUND_TEXT,
            "sources": [],
            "retrieved": retrieval["all_hits"],
            "keyword_ok": retrieval["keyword_ok"],
        }

    parsed, _ = _generate_answer(gemini_client, question, usable_hits, cfg.llm_model)
    return {
        "answer": parsed["answer"],
        "sources": parsed["sources"],
        "retrieved": retrieval["all_hits"],
        "keyword_ok": retrieval["keyword_ok"],
    }


def answer(question: str) -> dict:
    """Returns {"answer": <str>, "sources": [<page_or_chunk_id>, ...]}"""
    result = answer_with_details(question)
    return {"answer": result["answer"], "sources": result["sources"]}
