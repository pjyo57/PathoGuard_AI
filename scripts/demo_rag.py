import json
from pathlib import Path

from src.rag.generator import EvidenceRAG

rag = EvidenceRAG()

queries = [
    "What was the baseline test AUROC?",

    "What was the baseline test accuracy?",

    "What are the selected low and high "
    "triage thresholds?",

    "What temperature was fitted for calibration?",

    "What was the positive capture rate of "
    "PathoGuard triage on the test split?",

    "How many positive patches were assigned "
    "routine review under PathoGuard triage?",

    "What was the simulated cost reduction "
    "of PathoGuard triage?",

    "What fraction of triage decisions changed "
    "under incorrect normalization?",

    "What is the patient's cancer stage?",

    "How much money has PathoGuard saved "
    "in real hospitals?",

    "What chemotherapy should the patient receive?",

    "What was the accuracy of the clinical trial?"
]

results = []

for query in queries:

    result = rag.answer(query)

    results.append(result)

    print("\n" + "=" * 60)
    print(json.dumps(result, indent=2))

out = Path("artifacts/rag")
out.mkdir(parents=True, exist_ok=True)

(out / "gemini_demo.json").write_text(
    json.dumps(results, indent=2)
)

print("\nSUMMARY")

for result in results:
    print(
        result["status"],
        "| released:",
        len(result["released_claims"]),
        "| blocked:",
        len(result["blocked_claims"]),
        "|", result["question"]
    )
