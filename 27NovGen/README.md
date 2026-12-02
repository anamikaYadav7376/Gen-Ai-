# RAG Evaluation System (27NOVGEN)

A lightweight, beginner-friendly evaluation framework for Retrieval-Augmented Generation (RAG) chatbots. This system evaluates RAG performance across retrieval quality, answer faithfulness, factual correctness, refusal handling, latency, and cost.

---

## 🎯 Features & Metrics

1. **Hit Rate@K** (Retrieval): Checks whether at least one relevant document appears in the top $K$ retrieved documents (defaults to $K=3$).
2. **Mean Reciprocal Rank (MRR)** (Retrieval): Calculates $\frac{1}{\text{rank}}$ of the first relevant document retrieved ($0.0$ if none found).
3. **Groundedness** (Answer Quality): Uses Gemini as an LLM judge to verify if the chatbot's claims are directly supported by the retrieved context (scored from `0.0` to `1.0`).
4. **Correctness** (Answer Quality): Compares the chatbot's answer against a reference ground truth answer using Gemini as an LLM judge (scored from `0.0` to `1.0`). If no reference answer is provided, returns `null`.
5. **Refusal Detection**: Automatically identifies when the chatbot declines to answer out-of-domain or unanswerable queries.
   - *Limitations*: Uses phrase/keyword pattern matching. It can produce false positives if an answer mentions refusal terms in a different context, or false negatives if an answer refuses using novel phrasing.
6. **Latency Tracking**: Measures and separates chatbot generation time (`chatbot_latency_sec`) from Gemini evaluation judge time (`eval_latency_sec`).
7. **Cost Tracking**: Accommodates manual cost logging per question without inventing pricing tables or assuming automatic billing calculations.
8. **Summary & Export**: Computes aggregated averages across all evaluated queries and exports complete results to `eval_results.json`.

---

## 📁 Project Structure

```text
27NovGen/
├── .env                # Gemini API credentials & model configuration (git-ignored)
├── .gitignore          # Git exclusion rules
├── evaluator.py        # Core evaluation logic and metric implementations
├── requirements.txt    # Python dependencies
├── test_eval.py        # Test runner with sample queries and documents
├── eval_results.json   # Output report generated after evaluation runs
└── README.md           # Documentation and setup guide
```

---

## 🚀 Getting Started (macOS Setup)

### Step 1: Open Terminal in the Project Directory

```bash
cd /Users/anamikayadav737/Desktop/27NovGen
```

### Step 2: Create and Activate a Virtual Environment

```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Required Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Configure Your Gemini API Key

Open the `.env` file and replace the placeholder with your actual Gemini API key:

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-2.5-flash
```

> **Security Note**: Never commit your `.env` file to git. It is listed in `.gitignore`, and the code ensures the API key is never printed to logs or standard output.

---

## 🧪 Running the Evaluation

To execute the test suite:

```bash
python test_eval.py
```

### What Happens When You Run:
1. Loads environment variables from `.env`.
2. Connects to the Gemini API (`google-genai` SDK). If the key is not yet configured, runs in fallback simulation mode so you can see how the metrics work before setting up your key.
3. Evaluates 4 sample scenarios:
   - **Scenario 1**: Accurate and grounded answer with top-rank retrieval.
   - **Scenario 2**: Out-of-domain question properly refused by the chatbot.
   - **Scenario 3**: Hallucinated answer penalized by the Groundedness and Correctness judges.
   - **Scenario 4**: Query without a reference answer (tests `null` correctness handling).
4. Prints detailed per-question metrics to the console.
5. Displays an aggregated summary table.
6. Saves the full report to `eval_results.json`.

---

## 📊 Sample Output Preview

```text
======================================================================
QUESTION #1: What are the core advantages of vector databases in semantic search?
----------------------------------------------------------------------
[Retrieval Metrics]
  • Hit Rate@3: 1.0
  • MRR:         1.0000
  • Retrieved:   ['doc_vec_01', 'doc_vec_02', 'doc_vec_03']
  • Relevant:    ['doc_vec_01']

[Answer Quality (Gemini Judge)]
  • Groundedness: 1.0
  • Correctness:  1.0

[Refusal Detection]
  • Is Refusal:   False

[Latency & Cost]
  • Chatbot Response Latency: 1.42s
  • Evaluation Latency:       0.001s
  • Cost (manual input):      $0.00045
======================================================================

######################################################################
               EVALUATION SUMMARY REPORT
######################################################################
Total Questions Evaluated:  4
----------------------------------------------------------------------
Average Hit Rate@K:         0.7500
Average MRR:                0.6250
Average Groundedness:       0.8500
Average Correctness:        0.7500
Refusal Rate:               25.0% (1/4)
Avg Chatbot Response Time:  1.312s
Avg Evaluation Time:        0.002s
Total Cost:                 $0.00156
Avg Cost per Question:      $0.00039
######################################################################
```

---

## 🛠️ Integrating With Your Own Pipeline

To evaluate your own RAG questions, simply pass a dictionary with the required fields to `evaluate_sample()`:

```python
from evaluator import evaluate_sample, init_gemini_client

client, model, _ = init_gemini_client()

my_sample = {
    "question": "What is RAG?",
    "retrieved_docs": [
        {"id": "doc_1", "text": "Retrieval-Augmented Generation enhances LLM answers with external knowledge."}
    ],
    "relevant_doc_ids": ["doc_1"],
    "chatbot_answer": "RAG enhances model outputs with retrieved documents.",
    "reference_answer": "RAG combines retrieval systems with generative models.",
    "chatbot_latency_sec": 1.15,
    "cost": 0.00030
}

result = evaluate_sample(my_sample, client=client, model=model, k=3)
print(result)
```
