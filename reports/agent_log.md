
## Reliability Engine

AI assistance:
- Drafted src/schemas.py.
- Drafted src/decision.py.
- Drafted tests/test_decision.py.

Human responsibilities:
- Review implementation.
- Execute and verify automated tests.
- Confirm integration contract.
- Validate thresholds using held-out data.

## Medical Evidence Retrieval

AI assistance:
- Identified relevant medical literature.
- Drafted curated evidence passages.
- Implemented BM25 and TF-IDF retrieval.
- Implemented reciprocal rank fusion.
- Drafted retrieval evaluation and regression tests.

Human responsibilities:
- Verify medical source relevance.
- Review evidence summaries.
- Execute retrieval evaluation.
- Verify test results.

## Evidence-Grounded Reporting

AI assistance:
- Drafted structured assessment report schemas.
- Connected reliability engine with evidence retrieval.
- Implemented conditional retrieval and topic filtering.
- Drafted report safety and citation integrity tests.

Design decisions:
- BM25 selected using development benchmark results.
- Deterministic reporting used as the MVP baseline.
- Missing relevant evidence explicitly disclosed.
- No LLM override of classifier decisions.

Human responsibilities:
- Execute and verify tests.
- Verify medical source accuracy.
- Review generated assessments.
## Dashboard and audit verification

- Updated `dashboard/app.py` to show the recorded review separately from the original decision and use preset synthetic reviewer aliases and actions.
- Updated `src/audit.py` functions `log_event` and `read_events` to support isolated test paths and synchronize append and read within the local Streamlit process.
- Added `tests/test_audit.py` and `tests/test_dashboard.py` for persistence, review confirmation, decision preservation, the five scenarios and assessment output.
- Declared the Graphviz dependency and recorded results in `reports/dashboard_verification.md`.

## Medical evidence and expanded evaluation

- Revised and expanded data/knowledge_base/evidence.json after reviewing publication records and source passages. Isolated the original development corpus in evaluation/evidence_development_v1.json.
- Updated HybridRetriever initialization and generate_report to use verified benign literature while preserving the missing-evidence behavior with an explicit corpus omission in the demo.
- Implemented evaluate and main in evaluation/evaluate_retrieval_expanded.py. Saved per-query results and both answerable and unanswerable metrics.
- Updated dashboard/app.py, dashboard and report tests, README and reports/evidence_review.md. The benchmark led to retaining BM25.
