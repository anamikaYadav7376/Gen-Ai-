# TitanCloud SRE Incident Runbook RAG

Document-grounded Retrieval-Augmented Generation (RAG) system in Python 3.12+ using the Google Gemini API (`google-genai`), PyMuPDF, and persistent ChromaDB over [`titancloud_sre_incident_runbook_50p.pdf`](sample%20pdf/titancloud_sre_incident_runbook_50p.pdf).

## Project Structure

```text
project02/
├── sample pdf/titancloud_sre_incident_runbook_50p.pdf
├── rag.py             # PDF ingestion, chunking, Gemini embeddings, ChromaDB, retrieval, answer()
├── ingest.py          # Builds or rebuilds (--rebuild) the persistent vector DB
├── run_questions.py   # Runs the 5 assessment questions and writes outputs/
├── requirements.txt
├── .env / .env.example / .gitignore
├── README.md
└── outputs/
    ├── results.json
    └── results.md
```

## Setup From Scratch

1. **Get a free Gemini API key** at [Google AI Studio](https://aistudio.google.com/apikey).
2. **Configure `.env`** (copy `.env.example` if creating from scratch, and paste your key into `GEMINI_API_KEY`):
   ```bash
   cp .env.example .env
   # Edit .env and set GEMINI_API_KEY=your_actual_key
   ```
3. **Create a virtual environment and install dependencies** (Python 3.10+):
   ```bash
   python3.12 -m venv .venv
   source .venv/bin/activate
   pip install -r requirements.txt
   ```
4. **Ingest the PDF into ChromaDB**:
   ```bash
   python ingest.py
   # To delete and re-embed from scratch:
   python ingest.py --rebuild
   ```
5. **Run the 5 assessment questions**:
   ```bash
   python run_questions.py
   ```

## Design Choices

- **PDF Extraction (`pymupdf`)**: Extracts all 50 pages (1-based page numbers, 75,584 characters total), normalizing horizontal whitespace while preserving line breaks, tables, numbers, percentages, error codes, and thresholds verbatim. Warns if any page has no extractable text.
- **Page-Bounded Chunking**: `CHUNK_SIZE=900` and `CHUNK_OVERLAP=180`, splitting on paragraph/line/sentence boundaries without crossing page boundaries. Produces 100 chunks with metadata `chunk_id` (`"p{page}_c{index}"`), `page` (`int`), and `source`.
- **Gemini Embeddings (`gemini-embedding-001`)**: Uses `google-genai` with `task_type="RETRIEVAL_DOCUMENT"` for chunks and `task_type="RETRIEVAL_QUERY"` for questions, batched (`<=100` per request) with exponential backoff on 429/5xx errors and automatic fallback via `client.models.list()` if a model name is rejected.
- **Vector Store (`chromadb`)**: `PersistentClient` at `./chroma_db`, collection `titancloud_runbook`, configured with cosine distance (`hnsw:space: cosine`) and precomputed embeddings (`embedding_function=None`).
- **Retrieval & Guardrails**: `TOP_K=5` with tuned `DISTANCE_THRESHOLD=0.30` (in-domain supporting chunks scored `0.1950–0.2754` cosine distance while out-of-domain queries scored `>= 0.3480`) plus a keyword-overlap safety check so out-of-domain queries fail closed to `[not found]`.
- **Grounded Generation (`gemini-3.5-flash` fallback from `gemini-2.5-flash`, `temperature=0`)**: Configured `LLM_MODEL=gemini-2.5-flash` was rejected by the API, so `rag.py` automatically inspected `client.models.list()` and selected `gemini-3.5-flash`. Uses a strict document-only system instruction with a one-shot `[not found]` example, refusal detection, and `answer(question: str) -> dict` returning `{"answer": ..., "sources": [...]}` (only supporting chunk IDs) or `{"answer": "[not found]", "sources": []}`.

## How Persistence Works

- `ingest.py` builds the ChromaDB collection at `./chroma_db` and stores precomputed Gemini embeddings.
- On subsequent runs (`python ingest.py` without `--rebuild`, `python run_questions.py`, or calling `rag.answer(...)`), `get_or_build_collection()` checks if `titancloud_runbook` exists and has `count() > 0`.
- When present, it logs `Loaded existing collection with N chunks` and loads the collection directly **without** re-reading the PDF or calling the Gemini embedding API for documents—only the user's question is embedded at query time.
- Run `python ingest.py --rebuild` to delete the collection and re-embed all chunks.

## Final Assessment Outputs

| # | Question | Answer | Sources |
| --- | --- | --- | --- |
| Q1 | What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%? | 25% service credit | `p9_c1`, `p9_c2` |
| Q2 | When error code `ERR_PG_REPLICA_LAG` is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins? | Strictly 45 seconds. | `p22_c1` |
| Q3 | What is TitanCloud's current stock ticker price on the NASDAQ exchange? | `[not found]` | `[]` |
| Q4 | How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure? | 15 minutes total (10 minutes after L2 page) | `p41_c1` |
| Q5 | What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15? | `[not found]` | `[]` |
