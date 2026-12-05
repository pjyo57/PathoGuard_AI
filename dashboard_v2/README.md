# PathoGuard Dashboard V2

Dashboard V2 is an independent Streamlit frontend. It does not replace or modify
the existing `dashboard/` application.

## WSL startup

From the repository root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run dashboard_v2/app.py --server.address=127.0.0.1 --server.port=8504 --server.headless=true
```

Open `http://127.0.0.1:8504`.

With the existing Docker services, start V2 as an additional compose service:

```bash
docker compose -f compose.yaml -f compose.dashboard_v2.yaml up -d dashboard_v2
```

To connect to the Docker API:

```bash
export PATHOGUARD_BACKEND=api
export PATHOGUARD_API_URL=http://127.0.0.1:18000
python -m streamlit run dashboard_v2/app.py --server.address=127.0.0.1 --server.port=8504 --server.headless=true
```

The existing dashboard remains independently available with:

```bash
python -m streamlit run dashboard/app.py --server.address=127.0.0.1 --server.port=8501 --server.headless=true
```

## Seven-minute demo

1. **1 minute — Overview:** Explain that this is an assurance layer around a
   frozen PatchCamelyon ResNet50, not a diagnostic device.
2. **1 minute — Patch Assessment:** Select routine patch 350 and run it.
3. **1 minute — Safety:** Show the quality, calibration and triage gates.
4. **1 minute — Adversarial cases:** Run uncertain patch 9 and high-priority
   patch 26, then compare their calibrated scores.
5. **1 minute — Evidence:** Ask an internal evidence question and then ask
   an unsupported clinical question to demonstrate refusal.
6. **1 minute — Assurance:** Review triage artifacts and controlled drift.
7. **1 minute — Operations:** Record human review and show the audit/export
   workflow, while reiterating the research-only scope.

## Verification scope

V2 uses the existing pipeline, API contracts, audit events and frozen artifacts.
It does not train a model, alter thresholds, expose ground-truth labels during
inference, or claim clinical validation.

## Usability principles

The interface applies the ten Nielsen usability heuristics:

1. **System status:** Backend availability, assessment progress and safety-gate outcomes are visible.
2. **Real-world language:** Patch-level terms and human-readable decision labels are used.
3. **User control:** Navigation remains available; users can change the input or clear a previous result.
4. **Consistency:** Similar statuses, labels and controls are used across pages.
5. **Error prevention:** Invalid inputs disable assessment; contract requirements and review confirmation are explicit.
6. **Recognition over recall:** Curated scenarios, example questions and visible assessment context are provided.
7. **Flexibility:** Users can choose curated patches, dataset indices or image uploads.
8. **Minimalist design:** Detailed claim and audit data stay behind expanders or export actions.
9. **Error recovery:** Failures state that no result was released and provide a next step or technical error category.
10. **Help and documentation:** Input help, research disclaimers and this quick-start/demo guide are included.
