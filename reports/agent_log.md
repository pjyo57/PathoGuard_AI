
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

## Dashboard V2

AI assistance:
- Created a separate `dashboard_v2/` Streamlit frontend without modifying or replacing `dashboard/`.
- Connected the V2 overview, assessment, evidence, assurance, human-review and operations pages to existing local/API interfaces and frozen artifacts.
- Added V2-specific startup documentation, environment example and Docker Compose configuration.
- Added focused Streamlit tests for the five curated assessment outcomes.

Human responsibilities:
- Execute and verify the V2 application at the desktop and laptop resolutions.
- Confirm port availability and Docker API integration.
- Review the final visual hierarchy and accessibility.

Usability follow-up:
- Applied the ten Nielsen usability heuristics through visible service status, human-readable patch decisions, persistent navigation, explicit input guidance, disabled invalid actions, curated examples, flexible input modes, concise summaries, actionable error messages and startup/demo documentation.
- Made sidebar health polling bounded and cached so disconnected API checks do not block navigation.
- Added stale-result warnings, an explicit clear-result action and sidebar round-trip tests.
- Clarified the review indicator: valid and quality-gated cases require human review; invalid contracts must be corrected first.
- Focused V2 tests pass: 8 passed.
- Removed the Architecture destination from the V2 sidebar and deleted its standalone page; navigation tests assert the remaining destinations.

Assessment and evidence workflow follow-up:
- Kept the V2 design and navigation unchanged while making result rendering depend on actual backend status: rejected images do not expose model scores and are identified as rejection records, with readable quality or input-contract reasons.
- Matched recommended human actions to triage outcomes and recorded acknowledgement separately from the original assessment decision; invalid inputs must be corrected before acknowledgement.
- Enabled editable, arbitrary evidence questions, improved local retrieval fallback messaging, and supplied current-case facts only from the saved assessment record. Case-specific answers are hidden when the displayed assessment changes; clinical diagnosis and treatment questions remain out of scope.
- Added local/FastAPI parity checks using real PCam patches and rejected inputs, plus coverage for current-case answers, custom evidence retrieval, and clinical-scope refusals.
- Latest focused V2 test run: 22 passed. Latest full repository test run: 194 passed, with two upstream deprecation warnings.
- External Gemini answer generation was not exercised; local case answers, retrieval, and safe fallback behavior were tested.
