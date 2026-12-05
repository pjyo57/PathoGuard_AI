"""Evaluate lexical retrieval on a separate, harder development set."""

import json
from pathlib import Path

from src.rag.retriever import HybridRetriever


CASES = [
    ("paraphrase", "Which grade has separate, individually recognizable gland units?", ["E001"]),
    ("terminology", "Where do sieve-like cribriform formations and glomerulations fit?", ["E002"]),
    ("terminology", "How is central comedo-type necrosis categorized?", ["E003"]),
    ("ambiguity", "A few suspect fused glands sit between intact glands. What helps distinguish adjacent patterns?", ["E004", "E006"]),
    ("paraphrase", "How are higher-grade components quantified with multiple tumor foci?", ["E005"]),
    ("ambiguity", "How much do observers disagree around the lowest two grade groups?", ["E006"]),
    ("paraphrase", "Does a single local Gleason pattern determine the overall grade group?", ["E007", "E010"]),
    ("terminology", "How low can a combined score be in current grading practice?", ["E008"]),
    ("terminology", "Which stain can highlight basal cells in benign acini?", ["E009", "E011"]),
    ("paraphrase", "Can the dominant patch annotation hide a minority pattern?", ["E010"]),
    ("ambiguity", "Can benign atrophy mimic prostate carcinoma despite gaps in basal cells?", ["E011"]),
    ("out_of_domain", "How does basalt solidify after a volcanic eruption?", []),
    ("out_of_domain", "How are tomato glands and leaf anatomy identified?", []),
    ("insufficient", "What is the optimal probability cutoff for this prostate grading model?", []),
    ("insufficient", "What is the patient's Gleason score from one G4 patch?", []),
]

METHODS = ("bm25", "tfidf", "hybrid")
K = 3


def evaluate(retriever: HybridRetriever, method: str) -> dict:
    outcomes = []
    for kind, query, relevant in CASES:
        ranked = [item["id"] for item in retriever.search(query, top_k=K, method=method)]
        ranks = [i for i, item in enumerate(ranked, start=1) if item in relevant]
        outcomes.append({
            "kind": kind, "query": query, "expected_ids": relevant,
            "retrieved_ids": ranked, "relevant_ranks": ranks,
        })

    answerable = [case for case in outcomes if case["expected_ids"]]
    unanswerable = [case for case in outcomes if not case["expected_ids"]]
    return {
        "answerable_questions": len(answerable),
        "unanswerable_questions": len(unanswerable),
        "recall_at_3": sum(
            len(case["relevant_ranks"]) / len(case["expected_ids"]) for case in answerable
        ) / len(answerable),
        "hit_rate_at_3": sum(bool(case["relevant_ranks"]) for case in answerable) / len(answerable),
        "mrr_at_3": sum(
            1 / case["relevant_ranks"][0] if case["relevant_ranks"] else 0
            for case in answerable
        ) / len(answerable),
        "unanswerable_no_result_rate": sum(
            not case["retrieved_ids"] for case in unanswerable
        ) / len(unanswerable),
        "cases": outcomes,
    }


def main() -> None:
    retriever = HybridRetriever()
    results = {method: evaluate(retriever, method) for method in METHODS}
    path = Path(__file__).resolve().parents[1] / "reports" / "retrieval_metrics_expanded.json"
    path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        method: {key: value for key, value in result.items() if key != "cases"}
        for method, result in results.items()
    }, indent=2))


if __name__ == "__main__":
    main()
