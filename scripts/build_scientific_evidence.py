import json
from pathlib import Path

docs = []


def add(id, source_id, title, url, topic, text):

    docs.append({
        "id": id,
        "source_id": source_id,
        "title": title,
        "url": url,
        "topic": topic,
        "source_type": "scientific",
        "text": text,
        "content_type": "paraphrased_summary"
    })


pcam_url = "https://patchcamelyon.grand-challenge.org/"

add(
    "SCI-PCAM-01",
    "PCAM-DATASET",
    "PatchCamelyon benchmark",
    pcam_url,
    "dataset",
    "PatchCamelyon is a binary image classification "
    "benchmark containing 327680 color histopathology "
    "patches of size 96 by 96 pixels, extracted "
    "from lymph node tissue scans."
)

add(
    "SCI-PCAM-02",
    "PCAM-LABELS",
    "PatchCamelyon labeling protocol",
    "https://huggingface.co/datasets/1aurent/PatchCamelyon",
    "dataset",
    "A positive label indicates tumor tissue within "
    "the central 32 by 32 pixel region. Tumor tissue "
    "outside the central region does not determine "
    "the binary label."
)

add(
    "SCI-PCAM-03",
    "PCAM-LABELS",
    "PatchCamelyon dataset splits",
    "https://huggingface.co/datasets/1aurent/PatchCamelyon",
    "dataset",
    "The dataset provides 262144 training examples "
    "and 32768 examples each for validation and test. "
    "The documented splits use nonoverlapping "
    "whole-slide images."
)

add(
    "SCI-VEELING-01",
    "VEELING-2018",
    "Rotation Equivariant CNNs for Digital Pathology",
    "https://arxiv.org/abs/1806.03962",
    "histopathology",
    "Veeling and colleagues investigated rotation "
    "and reflection symmetries in histopathology "
    "images. Their proposed architecture exploited "
    "these symmetries to improve prediction stability "
    "and tumor detection in their experiments."
)

add(
    "SCI-VEELING-02",
    "VEELING-2018",
    "Rotation Equivariant CNNs for Digital Pathology",
    "https://arxiv.org/abs/1806.03962",
    "histopathology",
    "The authors introduced a derived histopathology "
    "dataset and benchmark to facilitate comparison "
    "of machine learning models."
)

calibration_url = (
    "https://proceedings.mlr.press/v70/guo17a.html"
)

add(
    "SCI-CAL-01",
    "GUO-2017",
    "On Calibration of Modern Neural Networks",
    calibration_url,
    "calibration",
    "Confidence calibration concerns how closely "
    "predicted confidence corresponds to observed "
    "correctness. Modern neural networks can "
    "produce poorly calibrated confidence estimates."
)

add(
    "SCI-CAL-02",
    "GUO-2017",
    "On Calibration of Modern Neural Networks",
    calibration_url,
    "calibration",
    "Temperature scaling is a single-parameter "
    "post-processing calibration method. Guo and "
    "colleagues found it effective on most of "
    "the datasets they investigated."
)

add(
    "SCI-CAL-03",
    "GUO-2017",
    "On Calibration of Modern Neural Networks",
    calibration_url,
    "calibration",
    "The study identified network depth, width, "
    "weight decay and batch normalization as "
    "factors influencing confidence calibration."
)

path = Path(
    "data/knowledge_base/pcam_scientific_evidence.json"
)

path.parent.mkdir(parents=True, exist_ok=True)

path.write_text(
    json.dumps(docs, indent=2)
)

print("Scientific passages:", len(docs))

print("Unique sources:", len({
    d["source_id"] for d in docs
}))

assert len({d["id"] for d in docs}) == len(docs)

print("Corpus integrity check passed")
