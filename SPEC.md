# PathoGuard AI — System Specification

## 1. Problem Statement

Histopathology AI classifiers can produce incorrect
predictions with high confidence. Classification
accuracy alone is insufficient for reliable deployment
in high-stakes environments.

PathoGuard AI investigates how uncertainty-aware
prediction, evidence retrieval, controlled agents and
human oversight can improve the reliability and
auditability of AI-assisted prostate biopsy assessment.

## 2. Intended Users

- Pathology researchers
- Pathologists evaluating AI-assisted workflows
- Medical AI developers

This system is an educational research prototype,
not a clinically validated diagnostic device.

## 3. Input

- Prostate histopathology image patch
- Unique case identifier
- Optional reviewer metadata

## 4. Output

A structured assessment containing:

- Predicted patch class
- Class probabilities
- Confidence score
- Predictive entropy
- Image quality status
- Decision status
- Grad-CAM visualization
- Retrieved medical evidence
- Evidence citations
- Model version
- Tool execution trace
- Human review status

## 5. Vision Model

Proposed baseline: pretrained ResNet18.

Candidate classes:
- NC: Non-cancerous
- G3: Gleason pattern 3
- G4: Gleason pattern 4
- G5: Gleason pattern 5

The final label formulation must be verified against
the SICAPv2 dataset documentation.

Patch predictions must not be represented as
patient-level Gleason scores.

## 6. Decision Policy

Supported decision statuses:

- PROVISIONAL
- REVIEW_REQUIRED
- INVALID_INPUT

The decision engine shall consider:

- Model confidence
- Predictive entropy
- Image quality
- Evidence availability

Thresholds must be selected using validation data.

All valid assessments require human review.
The LLM cannot override the vision prediction
or the decision policy.

## 7. Retrieval System

The knowledge base shall contain curated prostate
histopathology literature and reference material.

Retrieval shall support:
- Semantic retrieval
- Keyword retrieval
- Hybrid ranking
- Source metadata
- Verifiable citations

Retrieved evidence provides general medical context.
It must not be presented as independent verification
of the image prediction.

## 8. Agent and Tool Contracts

Proposed tools:

- validate_image
- predict_patch
- get_model_metadata
- get_explanation_map
- search_evidence
- request_review
- save_review

The agent shall execute a bounded workflow.

Saving a human review requires explicit approval.

The agent must not access ground-truth labels
during normal inference.

## 9. Reproducibility

- Fixed random seeds
- Versioned configuration
- Patient-disjoint dataset splits
- Shared training and inference preprocessing
- Model and dataset metadata
- Experiment tracking
- Versioned model artifacts

## 10. Evaluation

Vision:
- Macro F1
- Balanced accuracy
- Per-class recall
- Confusion matrix

Decision policy:
- Coverage
- Selective risk
- Calibration error
- Risk-coverage curve

Retrieval:
- Recall@k
- MRR
- Citation validity
- Evidence faithfulness

System:
- Schema validity
- Tool execution correctness
- Safety test pass rate
- p50 and p95 latency
- Reproducibility
- Training-serving consistency

## 11. Deployment

- FastAPI
- Streamlit
- Docker
- DVC
- MLflow
- Automated tests
- GitHub Actions
- Structured monitoring logs

## 12. Acceptance Criteria

- Valid inputs produce schema-valid assessments.
- Invalid inputs are rejected safely.
- Uncertain predictions are escalated.
- Unsupported medical claims are not generated.
- Citations resolve to indexed sources.
- Human review cannot be bypassed.
- Model metadata accompanies every assessment.
- Evaluation labels are isolated from inference.
- Core inference is reproducible.

## 13. Out of Scope

- Independent clinical diagnosis
- Patient-level Gleason scoring
- Treatment recommendations
- Clinical validation
- Autonomous medical decision-making
