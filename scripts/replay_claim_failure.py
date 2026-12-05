import json
from pathlib import Path

from src.grounding import ClaimVerifier
from src.rag.claim_contract import normalize_claim

source = Path(
    "artifacts/rag/gemini_enriched.json"
)

rows = json.loads(source.read_text())

verifier = ClaimVerifier()

results = []

for row in rows:

    for blocked in row["blocked_claims"]:

        original = blocked["claim"]

        if original["source"] not in row["retrieved_sources"]:
            continue

        try:
            normalized = normalize_claim(original)
        except ValueError:
            continue

        before = verifier.verify(original)
        after = verifier.verify(normalized)

        result = {
            "question": row["question"],
            "original_claim": original,
            "normalized_claim": normalized,
            "before": before["status"],
            "after": after["status"],
            "recovered": (
                not before["release"]
                and after["release"]
            )
        }

        results.append(result)

        print(json.dumps(result, indent=2))

recovered = sum(
    r["recovered"] for r in results
)

summary = {
    "replayed_claims": len(results),
    "recovered_claims": recovered,
    "recovery_rate": (
        recovered / len(results)
        if results else 0
    ),
    "additional_llm_calls": 0
}

out = Path("artifacts/rag")

(out / "claim_replay.json").write_text(
    json.dumps({
        "summary": summary,
        "results": results
    }, indent=2)
)

print("\nREPLAY SUMMARY")
print(json.dumps(summary, indent=2))
