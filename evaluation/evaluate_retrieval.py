import json
from pathlib import Path

from src.rag.retriever import HybridRetriever


QUESTIONS = [
    {
        "query": "Individual well developed glands in pattern 3",
        "relevant": ["E001"],
    },
    {
        "query": "Cribriform and fused gland architecture",
        "relevant": ["E002", "E004"],
    },
    {
        "query": "Solid tumor and comedonecrosis",
        "relevant": ["E003"],
    },
    {
        "query": "Borderline poorly developed glands among well formed glands",
        "relevant": ["E004"],
    },
    {
        "query": "Different patterns and biopsy sampling",
        "relevant": ["E005"],
    },
    {
        "query": "Expert interpretation and limited evidence base",
        "relevant": ["E006"],
    },
    {
        "query": "Mapping Gleason scores to ISUP grade groups",
        "relevant": ["E007"],
    },
    {
        "query": "Historical Gleason patterns 1 and 2",
        "relevant": ["E008"],
    },
]


def evaluate(retriever, method, k=3):

    recalls = []
    reciprocal_ranks = []
    hits = []

    for question in QUESTIONS:

        results = retriever.search(
            question["query"],
            top_k=k,
            method=method,
        )

        retrieved = [
            result["id"] for result in results
        ]

        relevant = set(question["relevant"])

        found = relevant.intersection(retrieved)

        recalls.append(
            len(found) / len(relevant)
        )

        hits.append(int(bool(found)))

        rr = next(
            (
                1.0 / rank
                for rank, evidence_id in enumerate(
                    retrieved, start=1
                )
                if evidence_id in relevant
            ),
            0.0,
        )

        reciprocal_ranks.append(rr)

    n = len(QUESTIONS)

    return {
        "questions": n,
        "recall_at_3": sum(recalls) / n,
        "hit_rate_at_3": sum(hits) / n,
        "mrr_at_3": sum(reciprocal_ranks) / n,
    }


def main():

    retriever = HybridRetriever(Path(__file__).with_name("evidence_development_v1.json"))

    metrics = {}

    for method in ["bm25", "tfidf", "hybrid"]:

        metrics[method] = evaluate(
            retriever, method
        )

        print("\nMETHOD:", method)
        print(json.dumps(
            metrics[method], indent=2
        ))

    output = Path(
        "reports/retrieval_metrics.json"
    )

    output.write_text(
        json.dumps(metrics, indent=2)
    )

    print("\nSaved:", output)


if __name__ == "__main__":
    main()
