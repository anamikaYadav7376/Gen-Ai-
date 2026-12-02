from cross_encoder import rerank_documents

# Replace these examples with questions and distinctive relevant phrases
# that actually appear in your own PDF.
test_dataset = [
    {
        "question": "What is artificial intelligence?",
        "relevant_text": "artificial intelligence"
    },
    {
        "question": "What is machine learning?",
        "relevant_text": "machine learning"
    },
    {
        "question": "What is deep learning?",
        "relevant_text": "deep learning"
    }
]


def hit_rate_at_k(dataset, k=5):
    if not dataset:
        print("Test dataset is empty.")
        return 0.0

    hits = 0
    for item in dataset:
        question = item["question"]
        relevant_text = item["relevant_text"].casefold()

        # Evaluate the final reranked top-K results.
        results = rerank_documents(question, top_k=k, fetch_k=10)

        found = any(
            relevant_text in result["text"].casefold()
            for result in results
        )
        hits += int(found)

        print(f"Question: {question}")
        print(f"Relevant phrase found in top {k}: {found}\n")

    score = hits / len(dataset)
    print("========== HIT RATE EVALUATION ==========")
    print(f"Total questions: {len(dataset)}")
    print(f"Successful hits: {hits}")
    print(f"Hit Rate@{k}: {score:.2f} ({score * 100:.2f}%)")
    return score


if __name__ == "__main__":
    hit_rate_at_k(test_dataset, k=5)
