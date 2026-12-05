import json
from pathlib import Path

from src.rag.retriever import HybridRetriever

benchmark = [
    ("What was the baseline test AUROC?",
     "PG-BASELINE"),

    ("What was the baseline test accuracy?",
     "PG-BASELINE"),

    ("What are the selected low and high triage thresholds?",
     "PG-TRIAGE"),

    ("What temperature was fitted for calibration?",
     "PG-CALIBRATION"),

    ("What was the positive capture rate of PathoGuard triage on the test split?",
     "PG-TEST"),

    ("How many positive patches were assigned routine review under PathoGuard triage?",
     "PG-TEST"),

    ("What was the simulated cost reduction of PathoGuard triage?",
     "PG-TEST"),

    ("What fraction of triage decisions changed under incorrect normalization?",
     "PG-SKEW")
]

corpora = {
    "baseline":
        "artifacts/rag/internal_evidence_baseline.json",

    "enriched":
        "data/knowledge_base/pcam_internal_evidence.json"
}

metrics = {}

for version, path in corpora.items():

    retriever = HybridRetriever(path)

    metrics[version] = {}

    for method in ["bm25", "tfidf", "hybrid"]:

        ranks = []

        for question, expected in benchmark:

            docs = retriever.search(
                question,
                top_k=3,
                method=method
            )

            ids = [d["id"] for d in docs]

            rank = (
                ids.index(expected) + 1
                if expected in ids else 0
            )

            ranks.append(rank)

            print(
                version,
                method,
                "PASS" if rank else "MISS",
                expected,
                ids
            )

        n = len(ranks)

        metrics[version][method] = {
            "samples": n,
            "hit_at_1": sum(
                r == 1 for r in ranks
            ) / n,

            "hit_at_3": sum(
                r > 0 for r in ranks
            ) / n,

            "mrr_at_3": sum(
                1/r if r else 0 for r in ranks
            ) / n
        }

Path(
    "artifacts/rag/retrieval_comparison.json"
).write_text(
    json.dumps(metrics, indent=2)
)

print("\nRETRIEVAL COMPARISON")
print(json.dumps(metrics, indent=2))
