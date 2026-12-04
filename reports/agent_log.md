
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
