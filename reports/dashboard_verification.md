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

## Dashboard V2 verification

Verified December 6, 2026 in WSL with the repository virtual environment.

- Focused Streamlit AppTest suite: **6 passed** in 17.11 seconds.
- Full repository regression suite: **180 passed** in 55.11 seconds on the latest run.
- Independent V2 health endpoint responded `ok` on `127.0.0.1:8504`.
- The existing FastAPI API `/ready` endpoint remained healthy:
  `assessment_ready=true`, `evidence_initialized=true`.
- AppTest verified the five curated results:
  routine patch 350 at 0.01396747, uncertain patch 9 at 0.03934652,
  high-priority patch 26 at 0.90386599, blank quality rejection, and
  invalid 32 x 32 input rejection.
- No source changes were made to `dashboard/`, `.streamlit/config.toml`,
  Docker deployment files or backend business logic.
- Browser smoke check confirmed sidebar navigation to Patch Assessment and a successful curated routine assessment. Latest usability refinements were not re-screenshotted.
- Follow-up usability checks covered sidebar navigation returning to Patch
  Assessment and warnings when the selected patch differs from the displayed
  result. Focused V2 suite: **8 passed**.
- Sidebar API health checks use a two-second timeout and a five-second cache,
  keeping page navigation responsive if the API is unavailable.

## Assessment and evidence workflow regression

Verified with the repository Python environment after the assessment and Evidence Assistant fixes.

- Focused V2 workflow suite: **22 passed**. It covers the curated routine, uncertain and high-priority cases, real-image local/FastAPI assessment parity, quality and invalid-input rejection parity, review acknowledgement, case-bound evidence answers, custom evidence retrieval and refusal of clinical diagnosis/treatment requests.
- Full repository regression suite: **194 passed** in 66.01 seconds. Two upstream deprecation warnings were emitted by the installed OpenTelemetry and Starlette/httpx integrations.
- Invalid/quality-rejected outcomes are shown with rejection reasons and without model scores; reports for these outcomes are labeled rejection records. Valid decisions retain mandatory human oversight with decision-specific recommended actions.
- Current-case answers read from the saved assessment and are suppressed when the assessment case changes. Current-case fields are not sent to the evidence generator.
- External Gemini generation was not exercised. Local retrieval and safe handling of unsupported or unavailable answers were tested; end-to-end live generation remains unverified.
- Dashboard V1, model weights, frozen thresholds and experimental artifacts were not intentionally changed as part of this follow-up.
