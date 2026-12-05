import sys
import json
import time
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
import plotly.express as px
import streamlit as st

from src.schemas import DecisionPolicy
from src.report import generate_report
from src.rag.retriever import HybridRetriever
from src.audit import log_event, read_events


st.set_page_config(
    page_title="PathoGuard AI",
    page_icon="🛡️",
    layout="wide",
)


@st.cache_resource
def load_retriever(omit_benign_evidence: bool = False):
    excluded = frozenset({"NC"}) if omit_benign_evidence else frozenset()
    return HybridRetriever(excluded_topics=excluded)


retriever = load_retriever()


DEMO_CASES = {
    "Confident G4 prediction": {
        "probabilities": {
            "NC": 0.02,
            "G3": 0.03,
            "G4": 0.90,
            "G5": 0.05,
        },
        "image_quality_ok": True,
    },
    "Uncertain prediction": {
        "probabilities": {
            "NC": 0.20,
            "G3": 0.25,
            "G4": 0.35,
            "G5": 0.20,
        },
        "image_quality_ok": True,
    },
    "Ambiguous prediction": {
        "probabilities": {
            "NC": 0.45,
            "G3": 0.45,
            "G4": 0.05,
            "G5": 0.05,
        },
        "image_quality_ok": True,
    },
    "Poor image quality": {
        "probabilities": {
            "NC": 0.02,
            "G3": 0.03,
            "G4": 0.90,
            "G5": 0.05,
        },
        "image_quality_ok": False,
    },
    "NC with benign literature": {
        "probabilities": {
            "NC": 0.95,
            "G3": 0.02,
            "G4": 0.02,
            "G5": 0.01,
        },
        "image_quality_ok": True,
    },
}


DEMO_CASES["Insufficient NC evidence"] = DEMO_CASES["NC with benign literature"]


st.title("🛡️ PathoGuard AI")

st.caption(
    "Evidence-grounded and uncertainty-aware "
    "prostate histopathology assessment"
)

st.warning(
    "Research prototype — synthetic demonstration mode. "
    "Not intended for clinical diagnosis."
)


with st.sidebar:

    st.header("Assessment configuration")

    st.info("Synthetic demonstration mode")

    selected_case = st.selectbox(
        "Select demonstration case",
        list(DEMO_CASES),
        key="demo_scenario",
    )

    st.subheader("Reliability policy")

    confidence_threshold = st.slider(
        "Minimum confidence",
        0.25, 1.0, 0.80, 0.01,
    )

    entropy_threshold = st.slider(
        "Maximum normalized entropy",
        0.0, 1.0, 0.60, 0.01,
    )

    st.caption(
        "Illustrative thresholds only. "
        "Not clinically validated."
    )

    method = st.selectbox(
        "Retrieval method",
        ["bm25", "tfidf", "hybrid"],
    )

    run_assessment = st.button(
        "Run assessment",
        key="run_assessment",
        type="primary",
        use_container_width=True,
    )

    st.divider()

    st.metric(
        "Evidence passages",
        len(retriever.documents),
    )

    st.caption(
        "Human review is mandatory for every assessment."
    )


if run_assessment:

    payload = {
        "case_id": "demo-" + uuid4().hex[:8],
        "model_version": "synthetic-demo-v1",
        **DEMO_CASES[selected_case],
    }

    policy = DecisionPolicy(
        confidence_threshold=confidence_threshold,
        entropy_threshold=entropy_threshold,
    )

    omit_benign_evidence = selected_case == "Insufficient NC evidence"
    case_retriever = load_retriever(omit_benign_evidence)
    start = time.perf_counter()

    report = generate_report(
        payload,
        policy,
        case_retriever,
        method=method,
    )

    latency_ms = (
        time.perf_counter() - start
    ) * 1000

    event = log_event(
        "assessment",
        {
            "mode": "synthetic",
            "scenario": selected_case,
            "benign_evidence_omitted": omit_benign_evidence,
            "case_id": payload["case_id"],
            "model_version": payload["model_version"],
            "policy": policy.model_dump(),
            "decision": report.decision.model_dump(
                mode="json"
            ),
            "evidence_ids": [
                item.id for item in report.evidence
            ],
            "retrieval_method": method,
            "latency_ms": latency_ms,
        },
    )

    st.session_state["assessment"] = {
        "report": report.model_dump(mode="json"),
        "payload": payload,
        "benign_evidence_omitted": omit_benign_evidence,
        "policy": policy.model_dump(),
        "scenario": selected_case,
        "latency_ms": latency_ms,
        "event_id": event["event_id"],
        "review": None,
    }


assessment_tab, evaluation_tab, audit_tab, about_tab = st.tabs([
    "Assessment",
    "Evaluation",
    "Audit trail",
    "System architecture",
])


with assessment_tab:

    assessment = st.session_state.get(
        "assessment"
    )

    if assessment is None:

        st.info(
            "Select a demonstration case and "
            "click Run assessment."
        )

    else:

        report = assessment["report"]
        decision = report["decision"]
        payload = assessment["payload"]

        st.caption(
            f"Case: {decision['case_id']} | "
            f"Model: {decision['model_version']}"
        )

        st.caption(
            f"Executed scenario: {assessment['scenario']} | "
            f"Confidence threshold: "
            f"{assessment['policy']['confidence_threshold']:.2f} | "
            f"Entropy threshold: "
            f"{assessment['policy']['entropy_threshold']:.2f}"
        )

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Candidate class",
            decision["predicted_class"] or "N/A",
        )

        confidence = decision["confidence"]
        entropy = decision["entropy"]

        c2.metric(
            "Model probability",
            f"{confidence:.1%}"
            if confidence is not None else "N/A",
        )

        c3.metric(
            "Normalized entropy",
            f"{entropy:.3f}"
            if entropy is not None else "N/A",
        )

        c4.metric(
            "Assessment latency",
            f"{assessment['latency_ms']:.1f} ms",
        )

        left, right = st.columns([1, 1])

        with left:

            st.subheader("Vision prediction")

            probabilities = pd.DataFrame({
                "Class": list(
                    payload["probabilities"]
                ),
                "Probability": list(
                    payload["probabilities"].values()
                ),
            })

            fig = px.bar(
                probabilities,
                x="Class",
                y="Probability",
                color="Class",
                text_auto=".1%",
                range_y=[0, 1.1],
            )

            fig.update_layout(
                showlegend=False,
                height=340,
                margin=dict(
                    l=10, r=10, t=20, b=10
                ),
            )

            fig.update_yaxes(
                tickformat=".0%"
            )

            st.plotly_chart(
                fig,
                use_container_width=True,
            )

            st.caption(
                "Synthetic probabilities. "
                "No image inference performed."
            )

        with right:

            st.subheader("Reliability decision")

            status = decision["status"]

            if status == "PROVISIONAL":
                st.success("PROVISIONAL")

            elif status == "REVIEW_REQUIRED":
                st.warning(
                    "ABSTAINED — Priority review"
                )

            else:
                st.error("INVALID INPUT")

            for reason in decision["reasons"]:

                st.write(
                    "• " + reason.replace(
                        "_", " "
                    ).title()
                )

            st.write(report["summary"])

        st.divider()

        st.subheader("Medical literature context")

        st.caption(
            "Retrieved evidence describes general "
            "medical concepts. It does not establish "
            "features in a specific image."
        )

        if report["evidence_status"] == "AVAILABLE":

            for item in report["evidence"]:

                with st.expander(
                    f"[{item['id']}] {item['title']}",
                    expanded=True,
                ):

                    st.write(item["text"])

                    st.caption(
                        f"Topic: {item['topic']} | "
                        f"Retrieval score: "
                        f"{item['retrieval_score']:.4f}"
                    )

                    st.link_button(
                        "Open publication",
                        item["url"],
                    )

        else:
            if assessment["benign_evidence_omitted"]:
                st.caption("This scenario intentionally omits benign-tissue literature.")

            st.warning(
                "Relevant evidence is unavailable "
                "in the current knowledge base."
            )

        st.divider()

        st.subheader("Human review simulation")

        st.caption(
            "This records a simulated research reviewer "
            "action, not clinical approval."
        )

        if decision["status"] == "INVALID_INPUT":

            st.error(
                "Invalid assessments cannot be acknowledged."
            )

        elif assessment["review"] is None:

            st.info("Human review pending")
            with st.form("review_form"):
                reviewer = st.selectbox(
                    "Demo reviewer alias",
                    ["demo-reviewer-1", "demo-reviewer-2"],
                )

                action = st.radio(
                    "Review action",
                    [
                        "Acknowledge research output",
                        "Request further review",
                        "Reject assessment",
                    ],
                )

                confirmed = st.checkbox(
                    "I understand this is not a clinical diagnosis."
                )

                submitted = st.form_submit_button(
                    "Record review"
                )

                if submitted:

                    if not confirmed:
                        st.error(
                            "Confirmation is required."
                        )

                    else:

                        review = {
                            "case_id": decision["case_id"],
                            "assessment_event_id": assessment["event_id"],
                            "reviewer": reviewer,
                            "action": action,
                            "mode": "synthetic",
                        }

                        log_event(
                            "human_review",
                            review,
                        )

                        assessment["review"] = review
                        st.rerun()

        else:

            st.success(
                "Simulated review action recorded: "
                + assessment["review"]["action"]
            )

        with st.expander("Limitations"):

            for limitation in report["limitations"]:
                st.write("• " + limitation)

        st.download_button(
            "Download assessment JSON",
            data=json.dumps(
                assessment, indent=2
            ),
            file_name=(
                decision["case_id"] + ".json"
            ),
            mime="application/json",
        )


with evaluation_tab:

    st.header("Retrieval evaluation")

    st.caption(
        "Original eight-question development benchmark. "
        "Not independent clinical validation."
    )

    metrics_path = (
        ROOT / "reports" / "retrieval_metrics.json"
    )

    if metrics_path.exists():

        metrics = json.loads(
            metrics_path.read_text(encoding="utf-8")
        )

        df = pd.DataFrame(metrics).T

        st.dataframe(
            df,
            use_container_width=True,
        )

        plot_df = df.reset_index().rename(
            columns={"index": "Method"}
        )

        plot_df = plot_df.melt(
            id_vars="Method",
            value_vars=[
                "recall_at_3",
                "hit_rate_at_3",
                "mrr_at_3",
            ],
            var_name="Metric",
            value_name="Score",
        )

        fig = px.bar(
            plot_df,
            x="Metric",
            y="Score",
            color="Method",
            barmode="group",
            range_y=[0, 1.1],
            text_auto=".3f",
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

        st.info(
            "BM25 achieved the highest MRR@3 "
            "on the current development benchmark."
        )

    else:

        st.info(
            "Run the retrieval evaluation first."
        )

    st.subheader("Expanded retrieval benchmark")
    expanded_path = ROOT / "reports" / "retrieval_metrics_expanded.json"
    if expanded_path.exists():
        expanded = json.loads(expanded_path.read_text(encoding="utf-8"))
        columns = {
            "recall_at_3": "Recall@3",
            "hit_rate_at_3": "Hit Rate@3",
            "mrr_at_3": "MRR@3",
            "unanswerable_no_result_rate": "No result on unanswerable queries",
        }
        rows = {
            method: {label: result[key] for key, label in columns.items()}
            for method, result in expanded.items()
        }
        st.caption("11 answerable and 4 unanswerable development queries.")
        st.dataframe(pd.DataFrame.from_dict(rows, orient="index"))
        st.caption(
            "BM25 led on Recall@3 and MRR@3. Every method returned results "
            "for all four unanswerable queries. Retrieval rankings do not establish answerability."
        )

    st.subheader("Vision evaluation")

    st.info(
        "Pending trained-model integration "
        "and held-out SICAPv2 evaluation."
    )


with audit_tab:

    st.header("Assessment audit trail")

    events = read_events()

    st.metric(
        "Recorded events",
        len(events),
    )

    if events:

        rows = []

        for event in reversed(events):

            rows.append({
                "Timestamp": event["timestamp"],
                "Event": event["event_type"],
                "Case": event["data"].get("case_id"),
                "Mode": event["data"].get("mode"),
            })

        st.dataframe(
            pd.DataFrame(rows),
            use_container_width=True,
        )

        with st.expander("Raw event records"):
            st.json(events)

    else:

        st.info("No assessment events recorded.")


with about_tab:

    st.header("PathoGuard architecture")

    st.graphviz_chart("""
    digraph {
        rankdir=TB;
        node [shape=box, style=rounded];

        Vision [label="Vision prediction"];
        Contract [label="Structured validation"];
        Gate [label="Reliability gate"];
        Pass [label="Provisional"];
        Abstain [label="Abstain"];
        RAG [label="Medical evidence retrieval"];
        Report [label="Structured report"];
        Review [label="Mandatory human review"];
        Audit [label="Audit trail"];

        Vision -> Contract;
        Contract -> Gate;
        Gate -> Pass;
        Gate -> Abstain;
        Pass -> RAG;
        Abstain -> RAG;
        RAG -> Report;
        Report -> Review;
        Review -> Audit;
        Report -> Audit;
    }
    """)

    st.subheader("AIP concepts")

    st.markdown("""
    - Specification-driven development
    - Structured output validation
    - Uncertainty-aware operating policies
    - BM25 and TF-IDF retrieval
    - Reciprocal rank fusion
    - Evaluation-driven development
    - Citation integrity
    - Regression and safety testing
    - Human-in-the-loop workflows
    - Audit logging
    """)

    st.caption(
        "Developed by Jyothirmai Padavala and "
        "Arpit Malhotra | Plaksha University | MSAI 2026"
    )
