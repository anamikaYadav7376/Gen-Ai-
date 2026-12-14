"""Run the 5 assessment questions against the persisted RAG index and save outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from rag import (
    PROJECT_ROOT,
    answer_with_details,
    get_gemini_client,
    get_or_build_collection,
    load_settings,
)

ASSESSMENT_QUESTIONS = [
    "What exact service-credit percentage is owed to enterprise customers if monthly cluster uptime falls to 99.2%?",
    "When error code `ERR_PG_REPLICA_LAG` is triggered, what is the maximum replication-lag threshold, in seconds, before automatic failover begins?",
    "What is TitanCloud's current stock ticker price on the NASDAQ exchange?",
    "How many minutes does the L1 On-Call Engineer have to acknowledge a Severity-1 (P0) alert before it is escalated to the VP of Infrastructure?",
    "What is the approved procedure for replacing a cracked screen on a company-issued iPhone 15?",
]


def _escape_md_cell(value: str) -> str:
    return value.replace("|", "\\|").replace("\n", " ").strip()


def _save_outputs(results: list[dict], outputs_dir: Path) -> None:
    outputs_dir.mkdir(parents=True, exist_ok=True)

    json_path = outputs_dir / "results.json"
    json_path.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    lines = [
        "# TitanCloud SRE Runbook RAG Assessment Results",
        "",
        "| # | Question | Answer | Sources |",
        "| --- | --- | --- | --- |",
    ]
    for idx, item in enumerate(results, start=1):
        q_cell = _escape_md_cell(item["question"])
        a_cell = _escape_md_cell(item["answer"])
        s_cell = ", ".join(f"`{s}`" for s in item["sources"]) if item["sources"] else "[]"
        lines.append(f"| Q{idx} | {q_cell} | {a_cell} | {s_cell} |")

    md_path = outputs_dir / "results.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved results to {json_path} and {md_path}")


def main() -> int:
    try:
        settings = load_settings()
        # Validate API key before querying.
        get_gemini_client()
        collection = get_or_build_collection(settings=settings, rebuild=False)
    except Exception as exc:
        print(f"Startup error: {exc}", file=sys.stderr)
        return 1

    print(
        f"\nRunning {len(ASSESSMENT_QUESTIONS)} assessment questions "
        f"(TOP_K={settings.top_k}, DISTANCE_THRESHOLD={settings.distance_threshold})...\n"
    )

    saved_results: list[dict] = []

    for idx, question in enumerate(ASSESSMENT_QUESTIONS, start=1):
        print("=" * 80)
        print(f"Q{idx}: {question}")
        try:
            details = answer_with_details(question, collection=collection, settings=settings)
        except Exception as exc:
            print(f"Error answering Q{idx}: {exc}", file=sys.stderr)
            return 1

        print("\nTop retrieved chunks:")
        if not details["retrieved"]:
            print("  (none)")
        for hit in details["retrieved"]:
            preview = hit["text"].replace("\n", " ")
            if len(preview) > 140:
                preview = preview[:140] + "..."
            status = "PASS" if hit["passed_threshold"] else "FILTERED"
            print(
                f"  - {hit['chunk_id']} (page {hit['page']}, distance={hit['distance']:.4f}, "
                f"{status}): {preview}"
            )
        print(f"Keyword overlap check: {'PASS' if details['keyword_ok'] else 'FAIL'}")
        print(f"\nAnswer: {details['answer']}")
        print(f"Sources: {details['sources']}")

        saved_results.append(
            {
                "question": question,
                "answer": details["answer"],
                "sources": details["sources"],
            }
        )

    _save_outputs(saved_results, PROJECT_ROOT / "outputs")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
