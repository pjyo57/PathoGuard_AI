import sys
import json
import os
import httpx
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px

from src.image_input import decode_patch, load_test_patch
from src.pcam_pipeline import PCamPipeline
from src.pcam_report import PCamReportGenerator
from src.rag.evidence_assistant import EvidenceAssistant
from src.audit import log_event, read_events
from dashboard.drift_panel import render_drift_panel
from dashboard.rag_panel import render_rag_evaluation

from dashboard.assessment_panel import (
    render_triage_score,
    render_safety_pipeline,
    render_assessment_summary,
)

from dashboard.styles import apply_styles, render_brand
from src.api_client import PathoGuardAPIClient

API_MODE = (
    os.getenv("PATHOGUARD_BACKEND", "local") == "api"
)

@st.cache_resource
def load_api_client():
    return PathoGuardAPIClient()



ARTIFACTS = ROOT / "artifacts"

st.set_page_config(
    page_title="PathoGuard AI",
    page_icon="🛡️",
    layout="wide"
)


@st.cache_resource
def load_pipeline():
    return PCamPipeline()


@st.cache_resource
def load_report_generator():
    return PCamReportGenerator()


@st.cache_resource
def load_evidence_assistant():
    return EvidenceAssistant()


def read_json(relative_path):
    return json.loads(
        (ARTIFACTS / relative_path).read_text()
    )


def show_claims(claims):

    for claim in claims:

        if "statement" in claim:
            st.write(claim["statement"])
        else:
            st.write(
                f"**{claim.get('field', 'Claim')}**: "
                f"{claim.get('value')}"
            )

        st.caption(
            f"Source: {claim.get('source', 'Unknown')}"
        )

        if claim.get("source_url"):
            st.markdown(
                f"[Open scientific source]"
                f"({claim['source_url']})"
            )

        if claim.get("verification_method"):
            st.caption(
                "Verification: "
                + claim["verification_method"]
            )

        if claim.get("entailment_score") is not None:
            st.caption(
                f"NLI entailment: "
                f"{claim['entailment_score']:.4f}"
            )

        if claim.get("evidence"):
            with st.expander("Supporting passage"):
                st.write(claim["evidence"])


def show_artifact_image(relative_path):

    path = ARTIFACTS / relative_path

    if path.exists():
        st.image(str(path), width="stretch")
    else:
        st.warning(f"Missing artifact: {relative_path}")


policy = read_json("triage/triage_policy.json")
selected_policy = policy["selected_policy"]

low = selected_policy["low_threshold"]
high = selected_policy["high_threshold"]


apply_styles()

st.title("🛡️ PathoGuard AI", anchor=False)

render_brand()


st.warning(
    "Research prototype — not a clinical diagnostic system. "
    "All assessments require human review. "
    "Use public research images only."
)

st.caption(
    "EXPERIMENTAL RESULTS — not live clinical performance"
)

headline = pd.read_csv(
    ARTIFACTS / "triage/test_policy_comparison.csv"
)

default = headline.loc[
    headline["policy"] == "default_0.5"
].iloc[0]

proposed = headline.loc[
    headline["policy"] == "pathoguard_triage"
].iloc[0]

k1, k2, k3, k4 = st.columns(4)

k1.metric(
    "Positive patch capture",
    f"{proposed['positive_capture']:.1%}",
    f"{(proposed['positive_capture'] - default['positive_capture'])*100:+.1f} pp"
)

k2.metric(
    "Missed escalations",
    f"{int(default['missed_positive'])} → "
    f"{int(proposed['missed_positive'])}"
)

k3.metric(
    "Simulated risk-cost reduction",
    f"{proposed['cost_reduction_pct']:.2f}%"
)

drift_path = ARTIFACTS / "drift/drift_results.json"

if drift_path.exists():

    drift_data = json.loads(drift_path.read_text())

    scenarios = [
        "blur", "bright", "dark",
        "color_shift", "noise", "blank"
    ]

    detected = sum(
        drift_data["results"][name]["status"] == "DRIFT"
        for name in scenarios
    )

    k4.metric(
        "Simulated drift detected",
        f"{detected}/{len(scenarios)}"
    )

else:
    k4.metric("Drift experiments", "Unavailable")

st.caption(
    "Triage evaluated on 2,000 balanced test patches. "
    "Cost weights are illustrative. "
    "Drift results are controlled batch experiments."
)

with st.sidebar:

    st.header("System configuration")

    if API_MODE:
        st.info("Backend: FastAPI service")

        try:
            load_api_client().health()
            try:
                readiness = load_api_client().ready()
                if readiness.get("assessment_ready"):
                    st.success("API connected · Assessment ready")
                else:
                    st.warning("API connected · Not ready")
            except Exception:
                st.warning("API connected · Assessment unavailable")
        except Exception:
            st.error("API unavailable")
    else:
        st.success("Backend: Local PCam inference")

    st.write("**Model:** ResNet50")
    st.write("**Dataset:** PatchCamelyon")
    st.write("**Input:** 96 × 96 RGB uint8")

    st.divider()

    st.subheader("Frozen operating policy")

    st.metric("Routine threshold", f"{low:.3f}")
    st.metric("High-priority threshold", f"{high:.3f}")
    st.metric("Temperature", f"{policy['temperature']:.4f}")

    st.caption(policy["policy_version"])

    st.divider()

    st.write("**AI in Practice | MSAI 2026**")
    st.write("Jyothirmai Padavala")
    st.write("Arpit Malhotra")
    st.caption("Faculty advisor: Dr. Subrat Panda")


tabs = st.tabs([
    "Assessment",
    "Evidence assistant",
    "Evaluation",
    "Human review",
    "Audit & monitoring",
    "Architecture"
])


# --------------------------------------------------
# Assessment
# --------------------------------------------------

with tabs[0]:

    st.header("Histopathology patch assessment")

    input_mode = st.radio(
        "Input source",
        [
            "Curated demonstration",
            "Test dataset index",
            "Upload research image"
        ],
        horizontal=True
    )

    image = None
    reference_label = None
    input_description = None

    if input_mode == "Curated demonstration":

        scenarios = {
            "Routine review — patch 350": 350,
            "Uncertain review — patch 9": 9,
            "High priority — patch 26": 26,
            "Quality failure — blank image": None,
            "Invalid contract — 32 × 32 image": -1
        }

        scenario = st.selectbox(
            "Demonstration scenario",
            list(scenarios)
        )

        index = scenarios[scenario]
        input_description = scenario

        try:
            if index is None:
                image = np.full(
                    (96, 96, 3), 255, dtype=np.uint8
                )

            elif index == -1:
                image = np.zeros(
                    (32, 32, 3), dtype=np.uint8
                )

            else:
                image, reference_label = load_test_patch(index)

        except Exception as exc:
            st.error(f"Dataset unavailable: {type(exc).__name__}")

    elif input_mode == "Test dataset index":

        index = int(st.number_input(
            "Test patch index",
            min_value=0,
            max_value=32767,
            value=26,
            step=1
        ))

        input_description = f"Test patch {index}"

        try:
            image, reference_label = load_test_patch(index)
        except Exception as exc:
            st.error(f"Dataset unavailable: {type(exc).__name__}")

    else:

        uploaded = st.file_uploader(
            "Upload a 96 × 96 RGB PNG or JPEG",
            type=["png", "jpg", "jpeg"]
        )

        if uploaded is not None:

            input_description = "Uploaded research patch"

            try:
                image = decode_patch(uploaded.getvalue())

            except Exception:
                st.error(
                    "Image rejected. Expected a valid "
                    "96 × 96 RGB PNG/JPEG under 2 MiB."
                )

                import hashlib

                fingerprint = hashlib.sha256(
                    uploaded.getvalue()
                ).hexdigest()

                rejected = st.session_state.setdefault(
                    "rejected_uploads", set()
                )

                if fingerprint not in rejected:

                    log_event(
                        "PCAM_UPLOAD_REJECTED",
                        {"reason": "INVALID_IMAGE_CONTRACT"}
                    )

                    rejected.add(fingerprint)

    left, right = st.columns([1, 2])

    with left:

        run = st.button(
            "Run real assessment",
            type="primary",
            disabled=image is None
        )


        if image is not None:
            st.image(
                image,
                width=280,
                caption="Selected input patch"
            )

            st.caption(
                f"Shape: {image.shape} | "
                f"Type: {image.dtype}"
            )

    if run and image is not None:

        st.session_state.pop("pcam_assessment", None)

        try:

            with st.spinner("Running PathoGuard pipeline..."):

                if API_MODE:
                    response = load_api_client().assess(image)
                    assessment = response["assessment"]
                    report = response["report"]
                else:
                    assessment = load_pipeline().assess(image)

                    report = load_report_generator().generate(
                        assessment
                    )

                st.session_state["pcam_assessment"] = {
                    "assessment": assessment,
                    "report": report,
                    "image": image.copy(),
                    "reference_label": reference_label,
                    "input_description": input_description,
                    "review": None
                }

        except httpx.HTTPStatusError as exc:

            if exc.response.status_code in (413, 422):
                st.warning(
                    "INPUT CONTRACT REJECTED — "
                    "Inference blocked. No model score released."
                )
            else:
                st.error(
                    "Assessment service unavailable. "
                    "No result has been released."
                )

        except Exception as exc:

            log_event(
                "PCAM_SYSTEM_ERROR",
                {"error_type": type(exc).__name__}
            )

            st.error(
                "Assessment unavailable. "
                "No inference result has been released."
            )

    record = st.session_state.get("pcam_assessment")

    with right:

        if record is None:

            st.info("Select an image and run the assessment.")

        else:

            assessment = record["assessment"]
            decision = assessment["decision"]

            if (
                image is None
                or not np.array_equal(image, record["image"])
                or input_description != record["input_description"]
            ):
                st.warning(
                    "The selected input has changed. "
                    "Results below belong to the previous assessment. "
                    "Run a new assessment to update them."
                )

            st.caption(
                "Last executed input: "
                + record["input_description"]
            )

            if decision == "HIGH_PRIORITY":
                st.error("HIGH-PRIORITY REVIEW")

            elif decision == "UNCERTAIN_REVIEW":
                st.warning("UNCERTAIN — DETAILED REVIEW")

            elif decision == "ROUTINE_REVIEW":
                st.info("ROUTINE REVIEW")

            elif decision == "QUALITY_REVIEW":
                st.warning("QUALITY REVIEW — INFERENCE BLOCKED")

            else:
                st.error("INVALID INPUT — INFERENCE BLOCKED")

            c1, c2, c3 = st.columns(3)

            raw = assessment["raw_score"]
            calibrated = assessment["calibrated_score"]

            c1.metric(
                "Raw model score",
                f"{raw:.2%}" if raw is not None else "N/A"
            )

            c2.metric(
                "Calibrated score",
                f"{calibrated:.2%}"
                if calibrated is not None else "N/A"
            )

            c3.metric(
                "Pipeline latency",
                f"{assessment['latency_ms']:.1f} ms"
            )

            st.caption(
                "Patch-level scores, not patient-level "
                "cancer probabilities."
            )

            if calibrated is not None:

                render_triage_score(calibrated, low, high)

                if decision == "HIGH_PRIORITY":
                    st.write(
                        f"The calibrated score is at or above "
                        f"the high-priority threshold ({high})."
                    )

                elif decision == "ROUTINE_REVIEW":
                    st.write(
                        f"The calibrated score is at or below "
                        f"the routine threshold ({low})."
                    )

                else:
                    st.write(
                        "The calibrated score lies between "
                        "the two operating thresholds."
                    )

            st.write("**Human review required:** Yes")

    if record is not None:

        assessment = record["assessment"]
        report = record["report"]

        st.divider()

        st.subheader("Executed assessment")

        st.image(
            record["image"],
            width=160,
            caption=record["input_description"]
        )

        st.caption(f"Case ID: {assessment['case_id']}")

        c1, c2 = st.columns(2)

        with c1:

            st.subheader("Input and quality safeguards")

            quality = assessment.get("quality")

            if quality is None:
                st.error("Input contract failed")

            else:

                st.success("Input contract passed")

                if quality["passed"]:
                    st.success("Image quality gate passed")
                else:
                    st.warning("Image quality gate rejected input")

                metrics = quality["metrics"]

                q1, q2 = st.columns(2)
                q3, q4 = st.columns(2)

                q1.metric(
                    "Sharpness",
                    f"{metrics['sharpness']:.1f}"
                )

                q2.metric(
                    "Contrast",
                    f"{metrics['contrast']:.1f}"
                )

                q3.metric(
                    "Brightness",
                    f"{metrics['brightness']:.1f}"
                )

                q4.metric(
                    "Tissue fraction",
                    f"{metrics['tissue_fraction']:.1%}"
                )

                with st.expander("Raw quality measurements"):
                    st.json(metrics)

            st.write(
                "**Inference performed:**",
                assessment["inference_performed"]
            )

            render_safety_pipeline(assessment)

            st.write("**Decision reasons:**")
            st.write(assessment["reasons"])

        with c2:

            st.subheader("Verified assessment report")

            render_assessment_summary(assessment)

            summary = report["grounding_summary"]

            st.metric(
                "Supported claims",
                f"{summary['supported']}/{summary['total']}"
            )

            with st.expander("Inspect verified technical claims"):
                show_claims(report["released_claims"])

            if report["blocked_claims"]:
                with st.expander("Blocked claims"):
                    st.json(report["blocked_claims"])

        if record["reference_label"] is not None:

            with st.expander("Dataset reference label"):

                st.write(
                    "Positive reference patch"
                    if record["reference_label"] == 1
                    else "Negative reference patch"
                )

                st.caption(
                    "The reference label was not supplied "
                    "to the inference pipeline."
                )

        st.download_button(
            "Download assessment and verified report",
            data=json.dumps({
                "assessment": assessment,
                "report": report,
                "review": record["review"]
            }, indent=2),
            file_name=assessment["case_id"] + ".json",
            mime="application/json"
        )


# --------------------------------------------------
# Evidence assistant
# --------------------------------------------------

with tabs[1]:

    st.header("Evidence-grounded Q&A")

    st.caption(
        "Questions are checked against experimental artifacts "
        "or curated scientific literature. "
        "This assistant does not interpret image morphology."
    )

    mode = st.radio(
        "Evidence collection",
        ["internal", "scientific"],
        format_func=lambda x: {
            "internal": "PathoGuard experimental evidence",
            "scientific": "Scientific literature"
        }[x],
        horizontal=True
    )

    examples = {
        "internal": [
            "What was the baseline test AUROC?",
            "What was the positive capture rate of PathoGuard?",
            "How many positive patches were missed?",
            "What was the simulated risk-cost reduction?"
        ],
        "scientific": [
            "What is PatchCamelyon?",
            "What determines a positive PatchCamelyon label?",
            "What is temperature scaling?",
            "What is this patient's cancer stage?"
        ]
    }

    example = st.selectbox(
        "Example question",
        examples[mode],
        key=f"example_{mode}"
    )

    question = st.text_area(
        "Ask a question",
        value=example,
        max_chars=2000,
        key=f"question_{mode}_{example}"
    )

    if st.button("Retrieve and verify evidence", type="primary"):

        with st.spinner("Retrieving and verifying claims..."):

            st.session_state.pop("evidence_result", None)

            try:
                st.session_state["evidence_result"] = (
                    (
                        load_api_client()
                        if API_MODE
                        else load_evidence_assistant()
                    ).answer(
                        question,
                        mode=mode
                    )
                )
            except Exception:
                st.error(
                    "Evidence service unavailable. "
                    "No claims have been released."
                )

    result = st.session_state.get("evidence_result")

    if result:

        st.caption(
            f"Executed question: {result.get('question', '')}"
        )

        st.caption(f"Evidence mode: {result['mode']}")

        if result["status"] == "VERIFIED":
            st.success("Verified evidence available")
        else:
            st.warning(result["status"])

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Released claims",
            len(result["released_claims"])
        )

        c2.metric(
            "Blocked claims",
            len(result["blocked_claims"])
        )

        c3.metric(
            "Response latency",
            f"{result['assistant_latency_ms']:.0f} ms"
        )

        show_claims(result["released_claims"])

        if not result["released_claims"]:
            st.info(
                "No supported answer was released."
            )

        with st.expander("Retrieved source IDs"):
            st.json(result["retrieved_sources"])

        with st.expander("Verification details"):
            st.json(result["blocked_claims"])


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

with tabs[2]:

    st.header("Experimental evaluation")

    st.caption(
        "Balanced 2,000-patch test subset. "
        "Not clinical validation."
    )

    baseline = read_json("baseline/test_2000_metrics.json")

    df = pd.read_csv(
        ARTIFACTS / "triage/test_policy_comparison.csv"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric("Baseline AUROC", f"{baseline['auroc']:.4f}")
    c2.metric("Baseline accuracy", f"{baseline['accuracy']:.1%}")
    c3.metric(
        "Baseline sensitivity",
        f"{baseline['sensitivity']:.1%}"
    )

    st.subheader("Risk-aware operating point")

    st.dataframe(df, width="stretch")

    st.plotly_chart(
        px.bar(
            df,
            x="policy",
            y="missed_positive",
            color="policy",
            text_auto=True,
            title="Positive patches assigned routine review"
        ),
        width="stretch"
    )

    st.plotly_chart(
        px.bar(
            df,
            x="policy",
            y=["routine", "uncertain", "high_priority"],
            barmode="stack",
            title="Review workload distribution"
        ),
        width="stretch"
    )

    st.warning(
        "The policy increases elevated review workload. "
        "Risk-cost weights are illustrative, not measured "
        "hospital expenditure."
    )

    show_artifact_image("triage/test_cost_comparison.png")

    st.subheader("Probability calibration")

    show_artifact_image("calibration/reliability_diagram.png")

    with st.expander("Calibration experiment"):
        st.json(read_json("calibration/calibration.json"))

    st.subheader("Training-serving preprocessing skew")

    skew = read_json("robustness/preprocessing_skew.json")

    with st.expander("Skew experiment results", expanded=True):
        st.json(skew)

    st.subheader("Image corruption stress testing")

    show_artifact_image("robustness/corruption_examples.png")
    show_artifact_image("robustness/quality_gate_comparison.png")

    st.dataframe(
        pd.read_csv(ARTIFACTS / "robustness/stress_test.csv"),
        width="stretch"
    )

    st.caption(
        "Quality rejection is referral, not cancer detection. "
        "The gate has known color-shift and noise weaknesses."
    )

    render_rag_evaluation()

    with st.expander("Deterministic grounding metrics"):
        st.json(read_json("grounding/metrics.json"))

    with st.expander("Semantic grounding metrics"):
        st.json(read_json("semantic/metrics.json"))


# --------------------------------------------------
# Human review
# --------------------------------------------------

with tabs[3]:

    st.header("Human review simulation")

    st.info(
        "Reviewer actions are simulated research workflow "
        "events, not clinical approvals."
    )

    record = st.session_state.get("pcam_assessment")

    if record is None:

        st.info("Run an assessment first.")

    else:

        assessment = record["assessment"]

        st.write("**Case ID:**", assessment["case_id"])
        st.write("**Decision:**", assessment["decision"])

        st.image(record["image"], width=180)

        if record["review"] is not None:

            st.success("Review action recorded")
            st.json(record["review"])

        elif assessment["decision"] == "INVALID_INPUT":

            st.error(
                "Invalid inputs must be corrected before review."
            )

        else:

            with st.form("pcam_review_form"):

                reviewer = st.selectbox(
                    "Simulated reviewer",
                    ["research-reviewer-1", "research-reviewer-2"]
                )

                action = st.radio(
                    "Review action",
                    [
                        "Acknowledge research output",
                        "Request further review",
                        "Reject assessment"
                    ]
                )

                confirmed = st.checkbox(
                    "I understand this is not a clinical diagnosis."
                )

                submitted = st.form_submit_button("Record review")

            if submitted:

                if not confirmed:
                    st.error("Confirmation is required.")

                else:

                    review = {
                        "case_id": assessment["case_id"],
                        "reviewer": reviewer,
                        "action": action,
                        "decision": assessment["decision"],
                        "mode": "research_simulation"
                    }

                    log_event("PCAM_HUMAN_REVIEW", review)

                    record["review"] = review

                    st.rerun()


# --------------------------------------------------
# Audit and monitoring
# --------------------------------------------------

with tabs[4]:

    st.header("Operational audit and monitoring")

    if API_MODE:
        st.subheader("Backend operational metrics")

        try:
            backend = load_api_client().metrics()

            a, b, c, d = st.columns(4)

            a.metric(
                "Backend audit events",
                backend["audit_events"]
            )

            b.metric(
                "Backend assessments",
                backend["assessments"]
            )

            c.metric(
                "Backend system errors",
                backend["system_errors"]
            )

            latency = backend["mean_assessment_latency_ms"]

            d.metric(
                "Mean pipeline latency",
                f"{latency:.1f} ms"
                if latency is not None else "N/A"
            )

            st.caption(
                "Metrics reported directly by the FastAPI service."
            )

        except Exception:
            st.warning("Backend metrics unavailable.")

    st.subheader("Dashboard-accessible audit records")

    st.caption(
        "The development dashboard may use a separate local "
        "audit file. The Docker deployment shares an audit volume "
        "between the API and dashboard."
    )

    events = [
        event for event in read_events()
        if event["event_type"].startswith("PCAM_")
    ]

    assessments = [
        event["data"] for event in events
        if event["event_type"] == "PCAM_ASSESSMENT"
    ]

    reviews = [
        event["data"] for event in events
        if event["event_type"] == "PCAM_HUMAN_REVIEW"
    ]

    errors = [
        event for event in events
        if event["event_type"] == "PCAM_SYSTEM_ERROR"
    ]

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Audit events", len(events))
    c2.metric("Assessments", len(assessments))
    c3.metric("Review actions", len(reviews))
    c4.metric("System errors", len(errors))

    if assessments:

        assessment_df = pd.DataFrame(assessments)

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Quality referral rate",
            f"{(assessment_df['decision'] == 'QUALITY_REVIEW').mean():.1%}"
        )

        c2.metric(
            "Median pipeline latency",
            f"{assessment_df['latency_ms'].median():.1f} ms"
        )

        c3.metric(
            "P95 pipeline latency",
            f"{assessment_df['latency_ms'].quantile(0.95):.1f} ms"
        )

        counts = (
            assessment_df["decision"]
            .value_counts()
            .rename_axis("Decision")
            .reset_index(name="Count")
        )

        st.plotly_chart(
            px.bar(
                counts,
                x="Decision",
                y="Count",
                color="Decision"
            ),
            width="stretch"
        )

    st.caption(
        "Cumulative local demonstration events, not "
        "representative production traffic."
    )

    if events:

        rows = [{
            "Timestamp": event["timestamp"],
            "Event": event["event_type"],
            "Case": event["data"].get("case_id"),
            "Status": event["data"].get(
                "decision",
                event["data"].get("status")
            )
        } for event in reversed(events)]

        st.dataframe(
            pd.DataFrame(rows),
            width="stretch"
        )

        with st.expander("Raw audit records"):
            st.json(events[-50:])

        st.download_button(
            "Export audit events",
            data=json.dumps(events, indent=2),
            file_name="pathoguard_audit.json",
            mime="application/json"
        )


    st.divider()
    render_drift_panel()


# --------------------------------------------------
# Architecture
# --------------------------------------------------

with tabs[5]:

    st.header("PathoGuard system architecture")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        node [shape=box, style=rounded];

        Input [label="96x96 RGB patch"];
        Contract [label="Input contract"];
        Quality [label="Image quality gate"];
        Model [label="Frozen ResNet50"];
        Calibration [label="Temperature scaling"];
        Policy [label="Risk-aware triage"];
        Routine [label="Routine review"];
        Uncertain [label="Uncertain review"];
        High [label="High-priority review"];
        Rejected [label="Input/quality referral"];
        Report [label="Deterministically verified report"];
        Human [label="Mandatory human review"];
        Audit [label="Audit events"];
        Question [label="Evidence question"];
        RAG [label="Hybrid retrieval + Gemini"];
        Verify [label="Exact / semantic verification"];
        Evidence [label="Verified evidence or refusal"];

        Input -> Contract;
        Contract -> Quality [label="Pass"];
        Contract -> Rejected [label="Fail"];
        Quality -> Model [label="Pass"];
        Quality -> Rejected [label="Fail"];
        Model -> Calibration -> Policy;
        Policy -> Routine;
        Policy -> Uncertain;
        Policy -> High;
        Routine -> Report;
        Uncertain -> Report;
        High -> Report;
        Rejected -> Report;
        Report -> Human;
        Report -> Audit;
        Human -> Audit;
        Question -> RAG -> Verify -> Evidence;
        Evidence -> Audit;
    }
    """)

    st.subheader("AIP concepts implemented")

    st.markdown("""
    - Reproducible pretrained model evaluation
    - Cost-sensitive operating point selection
    - Confidence calibration and selective escalation
    - Input contracts and preprocessing skew detection
    - Image quality stress testing
    - BM25, TF-IDF and reciprocal rank fusion
    - Structured LLM output contracts
    - Deterministic and semantic evidence verification
    - Failure diagnosis and incident replay
    - Regression testing and human review
    - Audit logging and operational metrics
    """)

    st.subheader("Limitations")

    st.write(
        "Patch-level evaluation on a single dataset, "
        "increased review workload, assumed cost penalties "
        "and lack of clinical validation."
    )

    st.subheader("Future scope")

    st.write(
        "Whole-slide analysis, capacity-aware triage, "
        "out-of-distribution detection, visual explainability "
        "and multi-hospital clinical validation."
    )


    st.divider()

    st.subheader("Deployment and operational assurance")

    st.graphviz_chart("""
    digraph Deployment {
        rankdir=LR;
        node [
            shape=box,
            style="rounded,filled",
            fillcolor="#E5F3F3",
            color="#087F8C",
            fontname="Arial"
        ];

        UI [label="Streamlit Dashboard"];
        API [label="FastAPI Service"];
        Model [label="Frozen ResNet50"];
        Policy [label="Calibration + Triage"];
        Evidence [label="Evidence Verification"];
        Audit [label="Shared Audit Volume"];
        Monitor [label="Operational Metrics"];
        Drift [label="Batch Drift Experiments"];
        Review [label="Human Investigation"];

        UI -> API;
        API -> Model;
        Model -> Policy;
        Policy -> Evidence;
        Evidence -> API;
        API -> Audit;
        UI -> Audit;
        Audit -> Monitor;
        Drift -> Review;
        Monitor -> Review;
    }
    """)

    st.caption(
        "The dashboard and API run in separate Docker "
        "containers. Drift experiments are offline batch "
        "evaluations, not continuous production monitoring."
    )

    st.markdown("""
    **Operational safeguards**

    - Model checksum verification before inference.
    - Separate liveness and readiness checks.
    - Independent container prediction parity.
    - Persistent audit records across restarts.
    - Corrupted-model failure containment.
    - Statistical drift detection using PSI and KS tests.
    - Human investigation before any policy change.
    """)
