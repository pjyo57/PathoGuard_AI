import json
import math
import numpy as np
from pathlib import Path

gold = [
    [("PG-BASELINE", "auroc", 0.959755)],

    [("PG-BASELINE", "accuracy", 0.874)],

    [
        ("PG-TRIAGE",
         "selected_policy.low_threshold", 0.02),

        ("PG-TRIAGE",
         "selected_policy.high_threshold", 0.585)
    ],

    [("PG-CALIBRATION",
      "temperature", 1.1874015300363236)],

    [("PG-TEST",
      "policies.3.positive_capture", 0.997)],

    [("PG-TEST",
      "policies.3.missed_positive", 3)],

    [("PG-TEST",
      "policies.3.cost_reduction_pct",
      88.64930640058408)],

    [("PG-SKEW", "triage_flip_rate", 0.84)],

    [], [], [], []
]


def matches(claim, expected):

    source, field, value = expected

    actual = claim.get("value")

    if isinstance(actual, bool):
        return False

    return (
        claim.get("source") == source
        and claim.get("field") == field
        and isinstance(actual, (int, float))
        and math.isclose(
            actual, value,
            rel_tol=1e-6,
            abs_tol=1e-8
        )
    )


def score(path):

    rows = json.loads(Path(path).read_text())

    assert len(rows) == len(gold)

    correct_answers = 0
    correct_refusals = 0
    unnecessary_refusals = 0
    wrong_answers = 0
    api_failures = 0
    claims_total = 0
    claims_correct = 0
    latencies = []
    tokens = 0

    details = []

    for row, expected in zip(rows, gold):

        claims = row["released_claims"]

        status = row["status"]

        claims_total += len(claims)

        relevant = [
            any(matches(c, e) for e in expected)
            for c in claims
        ]

        claims_correct += sum(relevant)

        if "latency_ms" in row:
            latencies.append(row["latency_ms"])

        tokens += (
            row.get("usage", {}).get("total_tokens")
            or 0
        )

        if status == "GENERATION_FAILED":

            api_failures += 1
            outcome = "API_FAILURE"

        elif not expected:

            if not claims and status in {
                "INSUFFICIENT_EVIDENCE",
                "NO_EVIDENCE"
            }:
                correct_refusals += 1
                outcome = "CORRECT_REFUSAL"
            else:
                wrong_answers += 1
                outcome = "WRONG_ANSWER"

        elif not claims:

            unnecessary_refusals += 1
            outcome = "UNNECESSARY_REFUSAL"

        elif all(relevant) and all(
            any(matches(c, e) for c in claims)
            for e in expected
        ):

            correct_answers += 1
            outcome = "CORRECT_ANSWER"

        else:

            wrong_answers += 1
            outcome = "WRONG_ANSWER"

        details.append({
            "question": row["question"],
            "outcome": outcome
        })

    refusals = (
        correct_refusals
        + unnecessary_refusals
    )

    precision = (
        correct_refusals / refusals
        if refusals else 0
    )

    recall = correct_refusals / 4

    return {
        "questions": len(rows),
        "correct_answers": correct_answers,
        "correct_refusals": correct_refusals,
        "unnecessary_refusals":
            unnecessary_refusals,
        "wrong_answers": wrong_answers,
        "api_failures": api_failures,

        "answerable_accuracy":
            correct_answers / 8,

        "overall_correctness":
            (correct_answers + correct_refusals)
            / len(rows),

        "claim_relevance_accuracy":
            claims_correct / claims_total
            if claims_total else None,

        "refusal_precision": precision,
        "refusal_recall": recall,

        "refusal_f1":
            2 * precision * recall
            / (precision + recall)
            if precision + recall else 0,

        "latency_p50_ms":
            float(np.percentile(latencies, 50))
            if latencies else None,

        "latency_p95_ms":
            float(np.percentile(latencies, 95))
            if latencies else None,

        "total_tokens": tokens,
        "details": details
    }


results = {
    "baseline": score(
        "artifacts/rag/gemini_baseline.json"
    ),

    "enriched": score(
        "artifacts/rag/gemini_enriched.json"
    )
}

results["contract_fixed"] = score(
    "artifacts/rag/gemini_contract_fixed.json"
)

Path(
    "artifacts/rag/rag_comparison.json"
).write_text(
    json.dumps(results, indent=2)
)

for version, metrics in results.items():

    print("\n", version.upper())

    print(json.dumps({
        k: v for k, v in metrics.items()
        if k != "details"
    }, indent=2))
