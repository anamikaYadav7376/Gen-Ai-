# Basic PDF RAG Chatbot (Python + ChromaDB + Cross-Encoder)

A beginner-friendly, multi-file PDF RAG project. It uses:
- PyPDF for PDF text extraction
- fixed-character chunking with overlap
- Sentence Transformers for embeddings
- ChromaDB for vector storage
- a Cross-Encoder for reranking
- Gemini for grounded chatbot answers
- Hit Rate@K for a simple retrieval evaluation

## 1. Setup

Create and activate a virtual environment.

### macOS
```bash
python3 -m venv venv
source venv/bin/activate
```

### Windows
```bash
python -m venv venv
venv\\Scripts\\activate
```

Install dependencies:
```bash
pip install -r requirements.txt
```

## 2. Add your PDF and API key

1. Put a text-based PDF at `documents/sample.pdf`.
2. Copy `.env.example` to `.env`.
3. Add your Gemini API key to `.env`.

Get a key from https://aistudio.google.com/apikey

Scanned/image-only PDFs need OCR first.

## 3. Run in order

Run these commands from this project folder:

```bash
python load_document.py
python clean_document.py
python chunk_document.py
python embeddings.py
python vector_database.py
python cross_encoder.py
python chatbot.py
```

In a separate run, evaluate retrieval:
```bash
python evaluation.py
```

Run the ingestion steps again whenever you replace or update the PDF.

## 4. Configure evaluation questions

Edit `test_dataset` in `evaluation.py`. For each question, set `relevant_text` to a distinctive phrase that appears in a genuinely relevant PDF chunk. This starter evaluation uses phrase matching as a simple teaching aid; manually labelled relevant chunk IDs are better for rigorous evaluation.

## Notes

- First run downloads embedding and reranker models and may take several minutes.
- Gemini calls require internet access and a valid API key.
- The chatbot's refusal check is a simple relevance-score threshold, not a guarantee of perfect grounding. Adjust `MIN_RERANK_SCORE` after testing on your own documents.
- Cross-Encoder reranking can only reorder the candidates returned by vector search; it cannot find chunks that initial retrieval missed.
