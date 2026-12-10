import time
from dotenv import load_dotenv
from embedding import load_or_build_store
from retriver import ask
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
llm = ChatGoogleGenerativeAI(model="gemini-3.5-flash-lite")

TESTS = [
    ("What role does Krishna take on for Arjuna in the war?", "charioteer"),
    ("How many chapters does the Bhagavad Gita have?", "18 chapters"),
    ("Who narrates the events of the war to king Dhrutarashtra?", "Sanjaya"),
]


def answer_question(store, question, k=4):
    """Retrieve chunks and generate a grounded answer."""
    docs = ask(store, question, k=k)
    context = "\n".join(doc.page_content for doc in docs)
    prompt = f"Answer using only this context:\n{context}\n\nQuestion: {question}"
    return llm.invoke(prompt).text, docs, context


def check(prompt):
    """Run a PASS/FAIL LLM check."""
    return "PASS" in llm.invoke(prompt).text.upper()


if __name__ == "__main__":
    store = load_or_build_store("Sample pdf/The Bhagavad Gita.pdf")

    passed = 0
    rrs = []
    total_start = time.perf_counter()

    for q, expected in TESTS:
        t0 = time.perf_counter()
        answer, docs, context = answer_question(store, q)
        matches = [i for i, d in enumerate(docs, 1) if expected.lower() in d.page_content.lower()]
        rank = matches[0] if matches else None
        hits = len(matches)
        prs = hits / len(docs)
        grounded = check(
            f"Context:\n{context}\n\nAnswer:\n{answer}\n\n"
            "Is the answer supported by the context? Reply only PASS or FAIL."
        )
        correctness = check(
            f"Question: {q}\nExpected idea: {expected}\nAnswer: {answer}\n"
            "Reply only PASS or FAIL."
        )
        elapsed = time.perf_counter() - t0

        passed += correctness
        rrs.append(1 / rank if rank else 0)

        print(f"Question: {q}")
        print(f"Answer: {answer}")
        print(f"Context:\n{context}")
        print(f"Rank: {rank} | Hits: {hits}/{len(docs)} | Prs: {prs:.2f}")
        print(
            f"Grounded: {'PASS' if grounded else 'FAIL'} | "
            f"Correctness: {'PASS' if correctness else 'FAIL'} | "
            f"Time: {elapsed:.2f}s\n"
        )

    total_time = time.perf_counter() - total_start
    print(
        f"Score: {passed}/{len(TESTS)} | "
        f"MRR: {sum(rrs) / len(TESTS):.2f} | "
        f"Total time: {total_time:.2f}s"
    )
