import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

OUT = ROOT / "data/knowledge_base"
OUT.mkdir(parents=True, exist_ok=True)

sources = [
    (
        "PG-BASELINE",
        "baseline",
        "Independent test baseline",
        "artifacts/baseline/test_2000_metrics.json"
    ),
    (
        "PG-CALIBRATION",
        "calibration",
        "Temperature scaling experiment",
        "artifacts/calibration/calibration.json"
    ),
    (
        "PG-TRIAGE",
        "triage",
        "Fitted risk-aware triage policy",
        "artifacts/triage/triage_policy.json"
    ),
    (
        "PG-TEST",
        "evaluation",
        "Independent test policy evaluation",
        "artifacts/triage/test_evaluation.json"
    ),
    (
        "PG-QUALITY",
        "quality",
        "Image quality gate policy",
        "artifacts/robustness/quality_policy.json"
    ),
    (
        "PG-SKEW",
        "reproducibility",
        "Preprocessing skew experiment",
        "artifacts/robustness/preprocessing_skew.json"
    ),
    (
        "PG-ROBUSTNESS",
        "robustness",
        "Image corruption stress experiment",
        "artifacts/robustness/stress_test.json"
    )
]

documents = []

for doc_id, topic, title, source in sources:

    path = ROOT / source
    data = json.loads(path.read_text())

    documents.append({
        "id": doc_id,
        "topic": topic,
        "title": title,
        "source": source,
        "source_type": "internal_experiment",
        "text": title + ". " + json.dumps(data),
        "data": data
    })

documents.append({
    "id": "PG-SCOPE",
    "topic": "limitations",
    "title": "PathoGuard intended use and limitations",
    "source": "PathoGuard research prototype policy",
    "source_type": "internal_policy",
    "text": (
        "PathoGuard performs binary patch-level "
        "review prioritization using PatchCamelyon. "
        "It does not establish patient-level diagnosis, "
        "cancer stage, prognosis or treatment. "
        "All assessments require human review. "
        "The system has not been clinically validated "
        "or approved for clinical use."
    )
})

path = OUT / "pcam_internal_evidence.json"

path.write_text(
    json.dumps(documents, indent=2),
    encoding="utf-8"
)

print("Internal evidence documents:", len(documents))
print("Saved:", path)

for doc in documents:
    print(doc["id"], doc["title"])
