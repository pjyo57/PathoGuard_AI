# Dashboard and audit verification

Verified December 5, 2026 on Windows with Python 3.11 and Streamlit 1.58. WSL access was unavailable in this session.

- `python -m pytest tests/ -v` returned **33 passed** in 9.09 seconds. The host's AnyIO pytest plugin emitted one deprecation warning.
- Streamlit AppTest exercised confident G4, uncertain, tied, poor-quality and insufficient-NC-evidence scenarios. The quality gate abstained at 90% model probability.
- The review action required confirmation. The original reliability decision survived review and the linked review event was visible from a fresh app session.
- AppTest verified that Streamlit emitted a download URL, displayed the saved retrieval metrics and produced the Graphviz diagram specification.
- The original eight-question retrieval metrics reproduced exactly. BM25, TF-IDF and hybrid achieved MRR@3 of 1.000, 0.917 and 0.938, respectively. All three achieved 1.000 Recall@3 and Hit Rate@3 on this development benchmark.

The five scenarios use synthetic probabilities. The checkpoint and held-out SICAPv2 predictions were unavailable in the checkout.

## Expanded corpus verification

The expanded version returned **34 passed** in 9.03 seconds on the same environment. The dashboard regression now covers six synthetic scenarios, including benign literature available and explicitly omitted. See evidence_review.md for the harder retrieval results.

## Browser verification

A headless Chrome smoke test against the running Streamlit app verified the G4 publication link, rejection of an unconfirmed reviewer action, successful confirmed review, downloaded JSON filename and parsed contents, original decision and review linkage, the Evaluation and Audit trail tabs, and a rendered architecture SVG. The check used a separate temporary audit log.
