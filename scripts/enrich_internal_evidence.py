import json
import re
from pathlib import Path

path = Path(
    "data/knowledge_base/pcam_internal_evidence.json"
)

baseline = Path(
    "artifacts/rag/internal_evidence_baseline.json"
)

docs = json.loads(baseline.read_text())

descriptions = {
    "PG-BASELINE": (
        "Baseline ResNet50 test performance. "
        "Accuracy, AUROC, sensitivity, specificity, "
        "precision, F1 score and false negatives."
    ),

    "PG-CALIBRATION": (
        "Temperature scaling experiment. "
        "Calibration temperature, expected "
        "calibration error, ECE, Brier score "
        "and negative log likelihood."
    ),

    "PG-TRIAGE": (
        "Validation-selected risk-aware triage "
        "policy. Selected low and high thresholds, "
        "review costs and uncertainty handling."
    ),

    "PG-TEST": (
        "Held-out test split evaluation of "
        "PathoGuard triage. Positive capture rate, "
        "positive patches assigned routine review, "
        "missed positives, high priority precision, "
        "simulated cost reduction and review workload. "
        "The missed_positive field counts positive "
        "patches assigned routine review. "
        "The cost_reduction_pct field represents "
        "simulated cost reduction in percent. "
        "The positive_capture field represents the "
        "fraction of positive patches escalated "
        "to uncertain or high priority review."
    ),

    "PG-QUALITY": (
        "Image quality gate. Sharpness, contrast, "
        "brightness, tissue fraction and "
        "quality failure thresholds."
    ),

    "PG-SKEW": (
        "Incorrect normalization and preprocessing "
        "training-serving skew experiment. "
        "The triage_flip_rate field represents "
        "the fraction of triage decisions changed "
        "under incorrect normalization. "
        "Classification flip rate, probability "
        "shift and contract enforcement."
    ),

    "PG-ROBUSTNESS": (
        "Image corruption stress testing. "
        "Blur, brightness, darkness, noise, "
        "color shift, blank images and "
        "quality rejection."
    ),

    "PG-SCOPE": (
        "Intended use and limitations. "
        "Clinical validation, clinical approval, "
        "patient diagnosis, cancer staging, "
        "chemotherapy, prognosis, treatment "
        "and mandatory human review."
    )
}

for doc in docs:

    original = (
        json.dumps(doc["data"])
        if "data" in doc
        else doc["text"]
    )

    searchable = re.sub("_", " ", original)

    doc["text"] = (
        doc["title"] + ". "
        + descriptions[doc["id"]] + " "
        + searchable
    )

path.write_text(
    json.dumps(docs, indent=2)
)

print("Enriched documents:", len(docs))
