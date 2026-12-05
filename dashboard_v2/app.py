import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.api_client import PathoGuardAPIClient
from src.audit import log_event, read_events
from src.image_input import decode_patch, load_test_patch
from src.pcam_pipeline import PCamPipeline
from src.pcam_report import PCamReportGenerator
from src.rag.evidence_assistant import EvidenceAssistant
from src.rag.retriever import HybridRetriever
from dashboard_v2.styles import apply_styles
from dashboard_v2.workflows import (
    answer_current_case_question,
    explain_quality_reason,
    recommended_action,
)


API_MODE = os.getenv("PATHOGUARD_BACKEND", "local").lower() == "api"
ARTIFACTS = ROOT / "artifacts"

st.set_page_config(
    page_title="PathoGuard Assurance",
    page_icon="PG",
    layout="wide",
)
apply_styles()


@st.cache_resource
def api_client() -> PathoGuardAPIClient:
    return PathoGuardAPIClient()


@st.cache_resource
def pipeline() -> PCamPipeline:
    return PCamPipeline()


@st.cache_resource
def report_generator() -> PCamReportGenerator:
    return PCamReportGenerator()


@st.cache_resource
def evidence_assistant() -> EvidenceAssistant:
    return EvidenceAssistant()


def read_artifact(relative_path: str) -> Any:
    return json.loads((ARTIFACTS / relative_path).read_text())


def evidence_documents(mode: str, source_ids: list[str]) -> list[dict[str, Any]]:
    corpus_name = (
        "pcam_internal_evidence.json"
        if mode == "internal"
        else "pcam_scientific_evidence.json"
    )
    corpus_path = ROOT / "data" / "knowledge_base" / corpus_name
    documents = json.loads(corpus_path.read_text(encoding="utf-8"))
    by_id = {document["id"]: document for document in documents}
    return [by_id[source_id] for source_id in source_ids if source_id in by_id]


def retrieve_related_evidence(mode: str, question: str) -> list[dict[str, Any]]:
    corpus_name = (
        "pcam_internal_evidence.json"
        if mode == "internal"
        else "pcam_scientific_evidence.json"
    )
    retriever = HybridRetriever(
        ROOT / "data" / "knowledge_base" / corpus_name
    )
    return retriever.search(question, top_k=3, method="hybrid")


def api_rejection_detail(exc: httpx.HTTPStatusError) -> str:
    try:
        detail = exc.response.json().get("detail")
    except (ValueError, AttributeError):
        detail = None
    if isinstance(detail, str) and detail.strip():
        return detail
    return f"Backend rejected the input (HTTP {exc.response.status_code})."


def page_header(title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="pg-page-head"><h1>{title}</h1><p>{subtitle}</p></div>',
        unsafe_allow_html=True,
    )


def backend_status() -> str:
    if not API_MODE:
        return "Local pipeline"
    return backend_health(api_client().base_url)


@st.cache_data(ttl=5, show_spinner=False)
def backend_health(base_url: str) -> str:
    try:
        response = httpx.get(f"{base_url}/health", timeout=2.0)
        response.raise_for_status()
        return "FastAPI connected"
    except httpx.HTTPError:
        return "FastAPI unavailable"


with st.sidebar:
    st.markdown(
        '<div class="pg-brand"><div class="pg-mark">PG</div>'
        '<div><div class="pg-brand-name">PathoGuard AI</div>'
        '<div class="pg-brand-sub">AI Assurance Platform</div></div></div>',
        unsafe_allow_html=True,
    )
    page = st.radio(
        "Workspace",
        [
            "Overview",
            "Patch Assessment",
            "Evidence Assistant",
            "Model Assurance",
            "Human Review",
            "Operations",
        ],
        label_visibility="collapsed",
        help="Choose a workspace. Your current assessment remains available when you move between pages.",
    )
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    status = backend_status()
    dot = "#b83a4b" if "unavailable" in status.lower() else "#7aa66b"
    st.markdown(
        f'<div class="pg-status"><span class="pg-dot" style="background:{dot}"></span>'
        f'{status}</div>',
        unsafe_allow_html=True,
    )
    st.caption("Research prototype")
    st.caption("No clinical diagnosis")
    st.markdown("<div style='height:14px'></div>", unsafe_allow_html=True)
    st.markdown(
        "<div class='pg-team'>"
        "<div class='pg-team-title'>PROJECT TEAM</div>"
        "<div>Jyothirmai Padavala</div>"
        "<div>Arpit Malhotra</div>"
        "<div class='pg-team-advisor'>Faculty advisor: Dr. Subrat Panda</div>"
        "</div>",
        unsafe_allow_html=True,
    )


if page == "Overview":
    page_header(
        "Assurance overview",
        "Safety and evidence grounding for histopathology model operations",
    )

    policy = read_artifact("triage/triage_policy.json")
    policy_row = policy["selected_policy"]
    triage = pd.read_csv(
        ARTIFACTS / "triage/test_policy_comparison.csv"
    ).set_index("policy")
    proposed = triage.loc["pathoguard_triage"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Positive capture", f"{proposed['positive_capture']:.1%}")
    c2.metric("Missed escalations", f"{int(proposed['missed_positive'])}")
    c3.metric("Simulated cost reduction", f"{proposed['cost_reduction_pct']:.1f}%")
    c4.metric("Human review", "Required")

    left, right = st.columns([1.45, 1])
    with left:
        st.subheader("Operating policy")
        st.caption(
            "Patch-level review prioritization. The current thresholds are "
            "demonstration settings, not clinically validated limits."
        )
        p1, p2, p3 = st.columns(3)
        p1.metric("Routine threshold", f"{policy_row['low_threshold']:.3f}")
        p2.metric("High-priority threshold", f"{policy_row['high_threshold']:.3f}")
        p3.metric("Temperature", f"{policy['temperature']:.4f}")

        st.subheader("Workflow")
        st.markdown(
            "<div class='pg-section'><strong>1. Contract and quality</strong>"
            "<p class='pg-caption'>Validate dimensions, encoding and image usability.</p>"
            "<strong>2. Calibrated triage</strong>"
            "<p class='pg-caption'>Route the patch to routine, uncertain or high-priority review.</p>"
            "<strong>3. Evidence and review</strong>"
            "<p class='pg-caption'>Ground the report and require explicit human acknowledgement.</p></div>",
            unsafe_allow_html=True,
        )

    with right:
        st.subheader("Model and dataset")
        st.markdown(
            "<div class='pg-section'>"
            "<strong>Model</strong><div class='pg-caption'>ResNet50 · PCam · frozen v1</div>"
            "<br><strong>Input</strong><div class='pg-caption'>96 × 96 RGB uint8</div>"
            "<br><strong>Clinical validation</strong><div class='pg-caption'>Not established</div>"
            "<br><strong>Policy version</strong>"
            f"<div class='pg-caption'>{policy['policy_version']}</div>"
            "</div>",
            unsafe_allow_html=True,
        )
        st.subheader("Frozen evaluation")
        st.caption("Controlled test split: 2,000 patches")
        st.metric("Positive patch capture", f"{proposed['positive_capture']:.1%}")
        st.caption(
            "The underlying experimental evidence is preserved in artifacts "
            "and is not regenerated for this interface."
        )


elif page == "Patch Assessment":
    page_header(
        "Patch assessment",
        "Run a real, auditable assessment against the existing safety pipeline",
    )

    col_input, col_result = st.columns([1, 1.55])
    record = st.session_state.get("pcam_v2_assessment")
    with col_input:
        st.subheader("Input")
        mode = st.radio(
            "Source",
            ["Curated scenario", "Test dataset index", "Upload research image"],
            horizontal=False,
            help="Choose a saved demonstration case, a dataset index, or a valid research image.",
            key="v2_assessment_source",
        )
        image = None
        description = None
        input_rejection = None

        if mode == "Curated scenario":
            scenarios = {
                "Routine review — patch 350": 350,
                "Uncertain review — patch 9": 9,
                "High priority — patch 26": 26,
                "Quality failure — blank image": None,
                "Invalid contract — 32 × 32 image": -1,
            }
            scenario = st.selectbox(
                "Demonstration scenario",
                list(scenarios),
                help="The curated cases cover routine, uncertain, high-priority, quality-rejected and invalid-contract outcomes.",
                key="v2_scenario",
            )
            index = scenarios[scenario]
            description = scenario
            try:
                if index is None:
                    image = np.full((96, 96, 3), 255, dtype=np.uint8)
                elif index == -1:
                    image = np.zeros((32, 32, 3), dtype=np.uint8)
                else:
                    image, _ = load_test_patch(index)
            except Exception as exc:
                st.error("Dataset unavailable. Check that the research data is mounted.")
                st.caption(f"Technical detail: {type(exc).__name__}")

        elif mode == "Test dataset index":
            index = st.number_input(
                "Test patch index",
                0,
                32767,
                26,
                1,
                help="Select an index from the available test split. Its reference label is not passed to inference.",
                key="v2_dataset_index",
            )
            description = f"Test patch {index}"
            try:
                image, _ = load_test_patch(int(index))
            except Exception as exc:
                st.error("Dataset patch unavailable. Check the index and dataset mount.")
                st.caption(f"Technical detail: {type(exc).__name__}")

        else:
            uploaded = st.file_uploader(
                "Upload 96 × 96 RGB PNG or JPEG",
                type=["png", "jpg", "jpeg"],
            )
            if uploaded:
                description = "Uploaded research patch"
                try:
                    image = decode_patch(uploaded.getvalue())
                except Exception as exc:
                    input_rejection = str(exc)
                    st.session_state.pop("pcam_v2_assessment", None)
                    st.session_state.pop("pcam_v2_review", None)
                    st.session_state["pcam_v2_input_rejection"] = {
                        "description": description,
                        "reason": input_rejection,
                    }
                    st.warning(
                        "Image rejected before inference. "
                        "Choose a valid 96 × 96 RGB PNG/JPEG under 2 MiB."
                    )

        if image is not None:
            st.session_state.pop("pcam_v2_input_rejection", None)

        if image is not None:
            st.image(image, caption=description, width=280)
            st.caption(f"Shape: {image.shape} | dtype: {image.dtype}")
        st.caption("Input contract: 96 × 96 RGB PNG/JPEG, at most 2 MiB.")
        run_col, clear_col = st.columns(2)
        with run_col:
            run = st.button(
                "Run assessment",
                type="primary",
                disabled=image is None,
                help="Runs quality checks, model inference when eligible, calibration and review triage.",
            )
        with clear_col:
            if st.button(
                "Clear result",
                disabled=record is None,
                help="Remove the previous assessment from this session.",
            ):
                st.session_state.pop("pcam_v2_assessment", None)
                st.session_state.pop("pcam_v2_review", None)
                st.session_state.pop("pcam_v2_input_rejection", None)
                st.rerun()

    with col_result:
        st.subheader("Assessment result")

        if run:
            st.session_state.pop("pcam_v2_assessment", None)
            st.session_state.pop("pcam_v2_review", None)
            st.session_state.pop("pcam_v2_input_rejection", None)
            try:
                with st.spinner("Running calibration and safety gates..."):
                    if API_MODE:
                        response = api_client().assess(image)
                    else:
                        assessment = pipeline().assess(image)
                        report = report_generator().generate(assessment)
                        response = {"assessment": assessment, "report": report}
                st.session_state["pcam_v2_assessment"] = {
                    "assessment": response["assessment"],
                    "report": response["report"],
                    "image": image.copy(),
                    "description": description,
                    "review": None,
                }
                record = st.session_state["pcam_v2_assessment"]
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in (413, 422):
                    reason = api_rejection_detail(exc)
                    st.session_state["pcam_v2_input_rejection"] = {
                        "description": description,
                        "reason": reason,
                    }
                else:
                    log_event(
                        "PCAM_SYSTEM_ERROR",
                        {
                            "component": "dashboard_v2_assessment",
                            "error_type": type(exc).__name__,
                            "status_code": exc.response.status_code,
                        },
                    )
                    st.error("Assessment service returned an error. No result was released.")
                    st.caption(f"HTTP status: {exc.response.status_code}")
            except Exception as exc:
                log_event(
                    "PCAM_SYSTEM_ERROR",
                    {
                        "component": "dashboard_v2_assessment",
                        "error_type": type(exc).__name__,
                    },
                )
                st.error("Assessment unavailable. No inference result was released.")
                st.caption(f"Technical detail: {type(exc).__name__}")

        record = st.session_state.get("pcam_v2_assessment")
        input_rejection = st.session_state.get("pcam_v2_input_rejection")
        rejection_matches = (
            input_rejection is not None
            and input_rejection.get("description") == description
        )
        input_matches = (
            record is not None
            and image is not None
            and description == record["description"]
            and np.array_equal(image, record["image"])
        )
        if record is not None and not input_matches:
            st.warning(
                f"The result shown belongs to {record['description']}, not the currently selected input. "
                "Run a new assessment or clear the previous result."
            )
            record = None
        if record is None:
            if rejection_matches:
                st.warning("Invalid input — inference blocked")
                st.caption(input_rejection["reason"])
                r1, r2, r3, r4 = st.columns(4)
                r1.metric("Input contract", "Rejected")
                r2.metric("Quality gate", "Skipped")
                r3.metric("Inference", "Skipped")
                r4.metric("Recommended action", "Correct input")
                st.caption("No model score or assessment report was produced.")
            elif not (st.session_state.get("pcam_v2_assessment") and not input_matches):
                st.info("Select an input and run the assessment. Invalid inputs are blocked before inference.")
        else:
            assessment = record["assessment"]
            report = record["report"]
            decision = assessment["decision"]
            rejected = decision in {"QUALITY_REVIEW", "INVALID_INPUT"}
            labels = {
                "ROUTINE_REVIEW": ("Routine review", "#087f8c"),
                "UNCERTAIN_REVIEW": ("Uncertain — detailed review", "#b7791f"),
                "HIGH_PRIORITY": ("High-priority review", "#b83a4b"),
                "QUALITY_REVIEW": ("Quality review — inference blocked", "#b7791f"),
                "INVALID_INPUT": ("Invalid input — inference blocked", "#b83a4b"),
            }
            label, color = labels.get(decision, (decision, "#65788a"))
            case_id = assessment.get("case_id")
            case_caption = f"Case ID: {case_id}" if case_id else "Input rejected before case creation"
            st.markdown(
                f"<div class='pg-section'><strong style='color:{color}'>{label}</strong>"
                f"<br><span class='pg-caption'>{case_caption}</span></div>",
                unsafe_allow_html=True,
            )
            if not rejected and assessment.get("inference_performed") is True:
                m1, m2, m3 = st.columns(3)
                raw = assessment.get("raw_score")
                calibrated = assessment.get("calibrated_score")
                m1.metric("Raw model score", f"{raw:.2%}" if raw is not None else "Unavailable")
                m2.metric("Calibrated score", f"{calibrated:.2%}" if calibrated is not None else "Unavailable")
                if assessment.get("latency_ms") is not None:
                    m3.metric("Pipeline latency", f"{assessment['latency_ms']:.1f} ms")
                st.caption("Patch-level output, not a patient-level diagnosis.")
            elif rejected:
                st.info("Inference was blocked. No model scores were produced.")

            st.subheader("Safety gates")
            quality = assessment.get("quality")
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Input contract", "Rejected" if decision == "INVALID_INPUT" else "Passed")
            g2.metric("Quality gate", "Passed" if quality and quality["passed"] else ("Rejected" if quality else "Skipped"))
            g3.metric("Inference", "Completed" if assessment["inference_performed"] else "Skipped")
            review = record.get("review")
            g4.metric(
                "Review status",
                "Acknowledged" if review and review.get("status") == "ACKNOWLEDGED" else "Pending",
            )
            st.caption(f"Recommended action: {recommended_action(decision)}")
            if decision == "INVALID_INPUT":
                st.caption(
                    "Correct the input contract first; no assessment result is available for review."
                )

            if quality:
                if not quality["passed"]:
                    st.markdown("#### Quality rejection reasons")
                    for reason in quality["reasons"]:
                        st.warning(explain_quality_reason(reason))
                metrics = quality["metrics"]
                q1, q2, q3, q4 = st.columns(4)
                q1.metric("Sharpness", f"{metrics['sharpness']:.1f}")
                q2.metric("Contrast", f"{metrics['contrast']:.1f}")
                q3.metric("Brightness", f"{metrics['brightness']:.1f}")
                q4.metric("Tissue fraction", f"{metrics['tissue_fraction']:.1%}")

            if report:
                st.subheader(
                    "Verified rejection record"
                    if rejected
                    else "Verified technical assessment record"
                )
                summary = report["grounding_summary"]
                st.metric("Supported claims", f"{summary['supported']}/{summary['total']}")
                if report["released_claims"]:
                    with st.expander("Released technical claims"):
                        rows = [
                            {
                                "Source": claim.get("source"),
                                "Field": claim.get("field", claim.get("statement")),
                                "Value": json.dumps(
                                    claim.get("value", ""),
                                    ensure_ascii=False,
                                ),
                            }
                            for claim in report["released_claims"]
                        ]
                        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
                if report["blocked_claims"]:
                    st.warning(f"{len(report['blocked_claims'])} unsupported or contradictory claim(s) blocked")

                if case_id:
                    st.download_button(
                        "Export assessment record",
                        json.dumps({"assessment": assessment, "report": report}, indent=2),
                        file_name=f"{case_id}.json",
                        mime="application/json",
                    )


elif page == "Evidence Assistant":
    page_header(
        "Evidence assistant",
        "Ask project or scientific questions; current-case facts come from the saved assessment",
    )
    mode = st.radio(
        "Evidence source",
        ["internal", "scientific"],
        format_func=lambda value: (
            "PathoGuard experimental evidence"
            if value == "internal"
            else "Scientific literature"
        ),
        horizontal=True,
        key="v2_evidence_mode",
    )
    examples = {
        "internal": [
            "What was the baseline test AUROC?",
            "What was the positive capture rate of PathoGuard triage?",
            "What is the selected low threshold?",
            "What chemotherapy should the patient receive?",
        ],
        "scientific": [
            "What is PatchCamelyon?",
            "What determines a positive PatchCamelyon label?",
            "What is temperature scaling?",
            "What is this patient's cancer stage?",
        ],
    }
    example_key = f"v2_evidence_example_{mode}"
    question_key = f"v2_evidence_question_{mode}"
    if question_key not in st.session_state:
        st.session_state[question_key] = examples[mode][0]

    def sync_example(selected_mode: str) -> None:
        selected_key = f"v2_evidence_example_{selected_mode}"
        text_key = f"v2_evidence_question_{selected_mode}"
        st.session_state[text_key] = st.session_state[selected_key]

    st.selectbox(
        "Example question",
        examples[mode],
        key=example_key,
        on_change=sync_example,
        args=(mode,),
    )
    question = st.text_area(
        "Ask a question",
        max_chars=2000,
        key=question_key,
        help="You can edit an example or type any project or scientific question.",
    )
    if st.button("Retrieve and verify", type="primary"):
        if not question.strip():
            st.warning("Enter a question before retrieving evidence.")
            st.stop()

        current_record = st.session_state.get("pcam_v2_assessment")
        result = answer_current_case_question(question, current_record)
        if result is None:
            try:
                with st.spinner("Retrieving evidence and verifying claims..."):
                    if API_MODE:
                        result = api_client().answer(
                            question,
                            mode=mode,
                            top_k=3,
                        )
                    else:
                        result = evidence_assistant().answer(
                            question,
                            mode=mode,
                            top_k=3,
                        )
            except httpx.HTTPStatusError as exc:
                st.error(
                    f"Evidence service returned HTTP {exc.response.status_code}."
                )
                st.caption("No evidence-verified answer was released.")
                st.stop()
            except httpx.HTTPError as exc:
                st.error("Evidence service is unavailable.")
                st.caption(f"Technical detail: {type(exc).__name__}")
                st.stop()
            except Exception as exc:
                st.error("Evidence assistant failed before returning a result.")
                st.caption(f"Technical detail: {type(exc).__name__}")
                st.stop()

        st.session_state["v2_evidence_result"] = {
            "question": question,
            "mode": mode,
            "result": result,
            "assessment_case_id": (
                current_record.get("assessment", {}).get("case_id")
                if current_record
                else None
            ),
        }

    saved_answer = st.session_state.get("v2_evidence_result")
    if saved_answer:
        saved_result = saved_answer["result"]
        saved_status = saved_result.get("status")
        current_record = st.session_state.get("pcam_v2_assessment")
        current_case_id = (
            current_record.get("assessment", {}).get("case_id")
            if current_record
            else None
        )
        stale_case_result = (
            saved_status in {"CURRENT_CASE_RECORD", "NO_CURRENT_ASSESSMENT"}
            and saved_answer.get("assessment_case_id") != current_case_id
        )
    else:
        stale_case_result = False

    if saved_answer and stale_case_result:
        st.info("The current assessment changed. Ask again to refresh these case-specific facts.")
    elif saved_answer and (
        saved_answer["question"] != question
        or saved_answer["mode"] != mode
    ):
        st.info("The question or evidence source changed. Retrieve again to update the result.")
    elif saved_answer:
        result = saved_answer["result"]
        result_mode = saved_answer["mode"]
        status = result.get("status", "UNKNOWN")
        if status == "CURRENT_CASE_RECORD":
            st.subheader("Answer from current assessment record")
            st.caption(
                f"Case ID: {result.get('case_id') or 'Input rejected before case creation'}"
            )
        elif status == "VERIFIED" and result.get("answerable"):
            st.subheader("Evidence-verified answer")
        elif status == "OUT_OF_SCOPE":
            st.subheader("Out of scope")
            st.info(
                result.get(
                    "message",
                    "This question is outside the assistant's supported scope.",
                )
            )
        elif status == "NO_CURRENT_ASSESSMENT":
            st.subheader("No current assessment")
            st.info(result.get("message"))
        elif status in {"GENERATION_FAILED", "EVIDENCE_UNAVAILABLE", "VERIFICATION_FAILED"}:
            st.subheader("Answer verification unavailable")
            st.warning(
                "No answer was verified. Related retrieved passages may still be inspected below."
            )
        elif status == "INSUFFICIENT_EVIDENCE":
            st.subheader("Could not verify an answer")
            st.info(
                "The retrieved evidence did not support a verifiable answer; "
                "see related passages below."
            )
        elif status == "NO_EVIDENCE":
            st.subheader("No supporting evidence found")
        else:
            st.subheader("Evidence result")

        for claim in result.get("released_claims", []):
            statement = claim.get("statement") or claim.get("field")
            st.markdown(f"**{statement}**")
            if claim.get("value") is not None:
                st.write(claim["value"])
            if claim.get("source"):
                st.caption(f"Source: {claim['source']}")
            if claim.get("source_url"):
                st.markdown(f"[Open source]({claim['source_url']})")
            if claim.get("evidence"):
                with st.expander("Verified supporting passage"):
                    st.write(claim["evidence"])

        if result.get("blocked_claims"):
            st.caption(
                f"{len(result['blocked_claims'])} claim(s) were blocked by verification."
            )

        source_ids = result.get("retrieved_sources", [])
        if not source_ids and status in {
            "EVIDENCE_UNAVAILABLE",
            "GENERATION_FAILED",
            "INSUFFICIENT_EVIDENCE",
            "NO_EVIDENCE",
        }:
            try:
                related = retrieve_related_evidence(
                    result_mode,
                    saved_answer["question"],
                )
                source_ids = [document["id"] for document in related]
            except (OSError, ValueError, KeyError) as exc:
                st.warning("Could not load related evidence passages.")
                st.caption(f"Technical detail: {type(exc).__name__}")
        if source_ids and status not in {"CURRENT_CASE_RECORD", "OUT_OF_SCOPE"}:
            documents = evidence_documents(result_mode, source_ids)
            if documents:
                st.markdown("#### Related retrieved evidence")
                if not result.get("answerable"):
                    st.caption(
                        "Retrieved passages only; these are not an answer verified for your question."
                    )
                for document in documents:
                    with st.expander(f"{document['id']} · {document['title']}"):
                        st.write(document["text"])
                        if document.get("url"):
                            st.markdown(f"[Open source]({document['url']})")
        st.caption(
            "Evidence provides general context; it does not establish clinical validity or diagnose an image."
        )


elif page == "Model Assurance":
    page_header(
        "Model assurance",
        "Frozen evaluation and controlled drift evidence",
    )
    policy = pd.read_csv(
        ARTIFACTS / "triage/test_policy_comparison.csv"
    )
    st.subheader("Triage operating policies")
    fig = px.bar(
        policy,
        x="policy",
        y="positive_capture",
        color="policy",
        text_auto=".1%",
        labels={"positive_capture": "Positive patch capture"},
    )
    fig.update_layout(
        showlegend=False,
        yaxis_tickformat=".0%",
        height=360,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    st.plotly_chart(fig, use_container_width=True)
    st.dataframe(
        policy.round(4),
        hide_index=True,
        use_container_width=True,
    )

    drift_path = ARTIFACTS / "drift/drift_results.json"
    if drift_path.exists():
        drift = read_artifact("drift/drift_results.json")
        st.subheader("Controlled drift monitoring")
        scenarios = ["blur", "bright", "dark", "color_shift", "noise", "blank"]
        detected = sum(
            drift["results"][name]["status"] == "DRIFT" for name in scenarios
        )
        d1, d2, d3 = st.columns(3)
        d1.metric("Reference patches", drift["reference_samples"])
        d2.metric("Corruption drift alerts", f"{detected}/{len(scenarios)}")
        d3.metric("Clean batch alerts", drift["clean_drift_alerts"])

        rows = []
        for name in scenarios:
            result = drift["results"][name]
            rows.append({
                "Scenario": name,
                "Status": result["status"],
                "Drifted features": len(result["drifted_features"]),
                "Quality rejection": result["quality_rejection_rate"],
            })
        st.dataframe(pd.DataFrame(rows).round(4), hide_index=True, use_container_width=True)


elif page == "Human Review":
    page_header(
        "Human review",
        "Review the latest assessment in a mandatory simulated workflow",
    )
    record = st.session_state.get("pcam_v2_assessment")
    if record is None:
        st.info("Run an assessment before opening a review.")
    else:
        assessment = record["assessment"]
        action = recommended_action(assessment["decision"])
        st.markdown(
            f"<div class='pg-section'><strong>Case</strong> "
            f"<span class='pg-caption'>{assessment['case_id']}</span>"
            f"<br><strong>Decision</strong> {assessment['decision']}"
            f"<br><strong>Recommended action</strong> {action}</div>",
            unsafe_allow_html=True,
        )
        if assessment["decision"] == "INVALID_INPUT":
            st.error("Correct the input contract before review; no assessment result is available.")
        else:
            review = record.get("review")
            if review and review.get("status") == "ACKNOWLEDGED":
                st.success("Human review acknowledged")
                st.dataframe(
                    pd.DataFrame([review]),
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                with st.form("v2_review"):
                    reviewer = st.selectbox(
                        "Reviewer",
                        ["research-reviewer-1", "research-reviewer-2"],
                    )
                    confirmed = st.checkbox(
                        "I acknowledge the recommended action and understand this is not a clinical diagnosis."
                    )
                    submitted = st.form_submit_button(f"Acknowledge: {action}")
                if submitted:
                    if not confirmed:
                        st.error("Confirmation is required.")
                    else:
                        review = {
                            "case_id": assessment.get("case_id"),
                            "reviewer": reviewer,
                            "action": action,
                            "decision": assessment["decision"],
                            "status": "ACKNOWLEDGED",
                            "mode": "research_simulation",
                            "timestamp": datetime.now(timezone.utc).isoformat(),
                        }
                        log_event("PCAM_HUMAN_REVIEW", review)
                        record["review"] = review
                        assessment["review_status"] = "ACKNOWLEDGED"
                        st.rerun()


elif page == "Operations":
    page_header(
        "Operations",
        "Backend readiness, audit activity and cumulative local events",
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Backend mode", "FastAPI" if API_MODE else "Local")
    c2.metric("Workspace status", backend_status())

    events = [
        event for event in read_events()
        if event["event_type"].startswith("PCAM_")
    ]
    c3.metric("Audit events", len(events))

    if API_MODE:
        try:
            metrics = api_client().metrics()
            m1, m2, m3, m4 = st.columns(4)
            m1.metric("Backend assessments", metrics["assessments"])
            m2.metric("Backend errors", metrics["system_errors"])
            latency = metrics["mean_assessment_latency_ms"]
            m3.metric(
                "Mean latency",
                f"{latency:.1f} ms" if latency is not None else "N/A",
            )
            m4.metric("Audit events", metrics["audit_events"])
        except Exception:
            st.warning("Backend metrics unavailable.")

    if events:
        rows = [
            {
                "Timestamp": event["timestamp"],
                "Event": event["event_type"],
                "Case": event["data"].get("case_id"),
                "Status": event["data"].get(
                    "decision", event["data"].get("status")
                ),
            }
            for event in reversed(events[-100:])
        ]
        st.subheader("Recent audit records")
        st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        st.download_button(
            "Export audit events",
            json.dumps(events, indent=2),
            file_name="pathoguard_audit.json",
            mime="application/json",
        )
    else:
        st.info("No local audit events are currently recorded.")


