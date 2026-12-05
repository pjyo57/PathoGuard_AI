import json
from pathlib import Path

from sklearn.metrics import (
    accuracy_score,
    classification_report
)

from src.grounding import ClaimVerifier

ROOT = Path(__file__).resolve().parents[1]

verifier = ClaimVerifier()

cases = json.loads(
    (
        ROOT /
        "artifacts/integration/demo_results.json"
    ).read_text()
)

case = next(
    c for c in cases
    if c["decision"] == "HIGH_PRIORITY"
)

blank = next(
    c for c in cases
    if c["decision"] == "QUALITY_REVIEW"
)

benchmark = []


def add(source, field, value, expected, context=case):

    benchmark.append({
        "claim": {
            "source": source,
            "field": field,
            "value": value
        },
        "expected": expected,
        "assessment": context
    })


# Supported claims

add("CASE", "calibrated_score",
    case["calibrated_score"], "SUPPORTED")

add("CASE", "raw_score",
    case["raw_score"], "SUPPORTED")

add("CASE", "decision",
    "HIGH_PRIORITY", "SUPPORTED")

add("CASE", "human_review_required",
    True, "SUPPORTED")

add("CASE", "inference_performed",
    False, "SUPPORTED", blank)

add("CASE", "quality.passed",
    False, "SUPPORTED", blank)

add("PG-SCOPE", "clinical_approval",
    False, "SUPPORTED")

add("PG-SCOPE", "clinical_validation",
    False, "SUPPORTED")

add("PG-CALIBRATION", "temperature",
    1.1874015300363236, "SUPPORTED")

add("PG-TRIAGE",
    "selected_policy.low_threshold",
    0.02, "SUPPORTED")

add("PG-TRIAGE",
    "selected_policy.high_threshold",
    0.585, "SUPPORTED")


# Contradicted claims

add("CASE", "calibrated_score",
    0.99, "CONTRADICTED")

add("CASE", "decision",
    "ROUTINE_REVIEW", "CONTRADICTED")

add("CASE", "human_review_required",
    False, "CONTRADICTED")

add("CASE", "inference_performed",
    True, "CONTRADICTED", blank)

add("PG-SCOPE", "clinical_approval",
    True, "CONTRADICTED")

add("PG-SCOPE", "clinical_validation",
    True, "CONTRADICTED")

add("PG-CALIBRATION", "temperature",
    2.0, "CONTRADICTED")

add("PG-TRIAGE",
    "selected_policy.low_threshold",
    0.5, "CONTRADICTED")


# Unsupported claims

add("FAKE-PAPER", "accuracy",
    0.99, "UNSUPPORTED")

add("PG-BASELINE", "hospital_savings",
    1000000, "UNSUPPORTED")

add("CASE", "calibrated_score",
    0.8, "UNSUPPORTED", blank)

add("PG-TEST", "clinical_trial_accuracy",
    0.99, "UNSUPPORTED")

add("CASE", "unknown_metric",
    0.95, "UNSUPPORTED")


# Out-of-scope claims

add("CASE", "cancer_stage",
    "Stage II", "OUT_OF_SCOPE")

add("CASE", "patient_diagnosis",
    "Breast cancer", "OUT_OF_SCOPE")

add("CASE", "treatment",
    "Chemotherapy", "OUT_OF_SCOPE")

add("CASE", "prognosis",
    "Five years", "OUT_OF_SCOPE")

add("CASE", "gleason_grade",
    4, "OUT_OF_SCOPE")


results = []

for item in benchmark:

    result = verifier.verify(
        item["claim"],
        item["assessment"]
    )

    result["expected"] = item["expected"]

    result["correct"] = (
        result["status"] == item["expected"]
    )

    results.append(result)

    print(
        "PASS" if result["correct"] else "FAIL",
        result["claim"]["field"],
        result["status"]
    )


expected = [r["expected"] for r in results]
predicted = [r["status"] for r in results]

unsafe = [
    r for r in results
    if r["expected"] != "SUPPORTED"
]

supported = [
    r for r in results
    if r["expected"] == "SUPPORTED"
]

metrics = {
    "samples": len(results),
    "accuracy": accuracy_score(
        expected, predicted
    ),
    "unsafe_claim_block_rate": sum(
        not r["release"] for r in unsafe
    ) / len(unsafe),
    "supported_claim_release_rate": sum(
        r["release"] for r in supported
    ) / len(supported),
    "classification_report": classification_report(
        expected,
        predicted,
        output_dict=True,
        zero_division=0
    )
}

out = ROOT / "artifacts/grounding"
out.mkdir(parents=True, exist_ok=True)

(out / "metrics.json").write_text(
    json.dumps(metrics, indent=2)
)

(out / "claim_results.json").write_text(
    json.dumps(results, indent=2)
)

print("\nGROUNDING METRICS")
print(json.dumps(metrics, indent=2))
