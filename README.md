# PathoGuard AI

PathoGuard AI is an educational research prototype for prostate histopathology assessment. The Streamlit demo takes synthetic patch-class probabilities through schema validation, a reliability gate, literature retrieval, a cited deterministic report and mandatory simulated human review.

## Run the demo

From the repository root in a Python environment:

```bash
python -m pip install -r requirements.txt
python -m streamlit run dashboard/app.py
python -m pytest tests/ -v
```

Select a scenario and run the assessment. The quality flag can trigger abstention even at 90% model probability. The demo can intentionally omit benign-tissue literature to demonstrate a provisional reliability decision with insufficient supporting evidence. A simulated reviewer must confirm the action before it is saved. Assessment and review events are linked by ID in an ignored local JSONL log at `artifacts/audit/events.jsonl`.

## Evaluation and scope

- The eight-question retrieval development benchmark is reproducible with `python -m evaluation.evaluate_retrieval`. BM25 achieved an MRR@3 of 1.000 on that benchmark.
- The separate 15-query benchmark runs with `python -m evaluation.evaluate_retrieval_expanded`. BM25 led with 0.864 Recall@3 and 0.818 MRR@3 on the 11 answerable queries. All methods returned hits for all four unanswerable queries. See [the evidence and benchmark notes](reports/evidence_review.md).
- The demonstration thresholds of 0.80 maximum-probability minimum and 0.60 normalized-entropy maximum are illustrative.
- The planned SICAPv2 integration requires the exported checkpoint, exact preprocessing, class mapping and patient-disjoint evaluation. Clinical performance and calibration are pending.

The prototype is for research and education. Literature provides general context and each valid assessment requires human review.

## Team

- Jyothirmai Padavala, reliability, retrieval, reporting and dashboard integration
- Arpit Malhotra, dataset preparation and vision-model integration

See [verified checks](reports/dashboard_verification.md) and [agent contributions](reports/agent_log.md).
