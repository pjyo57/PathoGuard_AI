import json
from pathlib import Path

from src.rag.semantic_verifier import (
    SemanticVerifier
)

baseline = json.loads(
    Path(
        "artifacts/semantic/"
        "scientific_rag_baseline.json"
    ).read_text()
)

verifier = SemanticVerifier()

results = []

for row in baseline:

    for blocked in row["blocked_claims"]:

        claim = blocked["claim"]

        checked = verifier.verify(
            claim,
            allowed_sources=set(
                row["retrieved_sources"]
            )
        )

        result = {
            "question": row["question"],
            "claim": claim,
            "before": blocked["status"],
            "after": checked["status"],
            "method": checked.get(
                "verification_method"
            ),
            "recovered": checked["release"]
        }

        results.append(result)

        print(json.dumps(result, indent=2))

summary = {
    "replayed_claims": len(results),
    "recovered_claims": sum(
        r["recovered"] for r in results
    ),
    "additional_llm_calls": 0
}

Path(
    "artifacts/semantic/semantic_replay.json"
).write_text(
    json.dumps({
        "summary": summary,
        "results": results
    }, indent=2)
)

print("\nREPLAY SUMMARY")
print(json.dumps(summary, indent=2))
