"""Central configuration for the Image-to-Text RAG pipeline."""

from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

# ---------------------------------------------------------------------------
# Project Paths
# ---------------------------------------------------------------------------
BASE_DIR: Path = Path(__file__).resolve().parent
PDF_PATH: Path = BASE_DIR / "hostel_handbook_scanned.pdf"
GOLDEN_CSV_PATH: Path = BASE_DIR / "golden_test_set.csv"
CHROMA_PERSIST_DIR: Path = BASE_DIR / "chroma_db"
RESULTS_CSV_PATH: Path = BASE_DIR / "results.csv"
TERMINAL_OUTPUT_PATH: Path = BASE_DIR / "terminal_output.txt"

# ---------------------------------------------------------------------------
# Student / Team & Run Metadata
# ---------------------------------------------------------------------------
# Replace with your actual name and roll number before running.
STUDENT_NAME: str = os.environ.get("STUDENT_NAME", "<MY NAME>")
ROLL_NO: str = os.environ.get("ROLL_NO", "<MY ROLL NO>")

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
RANDOM_SEED: int = 42


def set_global_seeds(seed: int = RANDOM_SEED) -> None:
    """Fix random seeds across Python, NumPy, and PyTorch (if installed)."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


# ---------------------------------------------------------------------------
# Step 1: OCR Extraction Settings
# ---------------------------------------------------------------------------
OCR_DPI: int = 300
OCR_METHOD_LABEL: str = f"OCR (Tesseract, {OCR_DPI} dpi)"

# ---------------------------------------------------------------------------
# Step 2: Text Cleaning Settings
# ---------------------------------------------------------------------------
HEADER_FOOTER_TEXT: str = "GREENFIELD COLLEGE | Hostel Handbook 2026-27"
PAGE_NUMBER_REGEX: str = r"(?im)^\s*page\s+\d+(?:\s+of\s+\d+)?\s*$"

# ---------------------------------------------------------------------------
# Step 3 & 4: Semantic Chunking & Embedding Settings
# ---------------------------------------------------------------------------
EMBEDDING_MODEL_NAME: str = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_SHORT_NAME: str = "all-MiniLM-L6-v2"
EMBEDDING_DIM: int = 384

SEMANTIC_SPLIT_THRESHOLD: float = 0.3
MIN_CHUNK_CHARS: int = 120
MAX_CHUNK_CHARS: int = 700

# ---------------------------------------------------------------------------
# Step 5: ChromaDB Vector Store Settings
# ---------------------------------------------------------------------------
CHROMA_COLLECTION_NAME: str = "hostel_handbook"
CHROMA_DISTANCE_METRIC: str = "cosine"

# ---------------------------------------------------------------------------
# Step 6: Hybrid Retrieval Settings
# ---------------------------------------------------------------------------
TOP_K: int = 3
RRF_K: int = 60
DENSE_CANDIDATE_K: int = 50  # Fetch broad dense candidates before RRF merge

STEP6_DEMO_QUESTION: str = (
    "I am going home for a week. Can I get money back for meals?"
)

# ---------------------------------------------------------------------------
# Step 7: Generation & Refusal Settings
# ---------------------------------------------------------------------------
REFUSAL_SIMILARITY_THRESHOLD: float = 0.3
REFUSAL_MESSAGE: str = "I couldn't find this in the document."

# Configure LLM provider & model (key is always read from env var LLM_API_KEY).
# Supported providers: "openai", "gemini", "anthropic", "none"
LLM_PROVIDER: str = os.environ.get("LLM_PROVIDER", "none")
LLM_MODEL: str = os.environ.get("LLM_MODEL", "")
LLM_API_KEY_ENV_VAR: str = "LLM_API_KEY"
LLM_TEMPERATURE: float = 0.0
LLM_TIMEOUT_SECONDS: int = 30

# Fallback demo questions if golden_test_set.csv is not yet loaded
DEFAULT_STEP7_DEMO_QUESTIONS: list[tuple[str, str]] = [
    ("Q1", "What are the hostel gate closing timings on weekdays and weekends?"),
    ("Q2", "What is the fine for keeping an electric kettle in the room?"),
    ("Q3", "What is the Wi-Fi password for the faculty lounge?"),
]

# ---------------------------------------------------------------------------
# Step 8: Evaluation Settings
# ---------------------------------------------------------------------------
FAITHFULNESS_TOKEN_OVERLAP_THRESHOLD: float = 0.55
FAITHFULNESS_SEMANTIC_THRESHOLD: float = 0.50
