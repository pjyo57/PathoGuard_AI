import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS = ROOT / "artifacts"


def load_json(relative_path):
    return json.loads(
        (ARTIFACTS / relative_path).read_text()
    )


def scientific_metrics(rows):

    answerable = [
        r for r in rows
        if r["expected_answerable"] is True
    ]

    unanswerable = [
        r for r in rows
        if r["expected_answerable"] is False
    ]

    answered = sum(
        r["answerable"] is True
        for r in answerable
    )

    refused = sum(
        r["answerable"] is False
        for r in unanswerable
    )

    return {
        "answered": answered,
        "answerable": len(answerable),
        "refused": refused,
        "unanswerable": len(unanswerable),
        "answer_rate": answered / len(answerable),
        "refusal_rate": refused / len(unanswerable),
        "overall_agreement": (
            (answered + refused) / len(rows)
        ),
    }


def render_rag_evaluation():

    st.subheader("Evidence grounding evaluation")

    try:
        comparison = load_json(
            "rag/frozen_v1/rag_comparison.json"
        )

        fresh = load_json(
            "rag/frozen_v1/generalization.json"
        )["metrics"]

        baseline = scientific_metrics(
            load_json(
                "semantic/frozen_v2/"
                "scientific_rag_baseline.json"
            )
        )

        hybrid = scientific_metrics(
            load_json(
                "semantic/frozen_v2/"
                "scientific_rag_hybrid.json"
            )
        )

    except (OSError, ValueError, KeyError) as exc:

        st.warning(
            "Frozen RAG evaluation artifacts "
            "are unavailable or invalid."
        )

        return

    internal_rows = []

    for key, label in [
        ("baseline", "Baseline"),
        ("enriched", "Enriched retrieval"),
        ("contract_fixed", "Contract corrected"),
    ]:

        m = comparison[key]

        internal_rows.append({
            "Experiment": label,
            "Answerable accuracy":
                m["answerable_accuracy"],
            "Overall correctness":
                m["overall_correctness"],
            "Refusal recall":
                m["refusal_recall"],
        })

    internal_rows.append({
        "Experiment": "Fresh questions",
        "Answerable accuracy":
            fresh["answerable_accuracy"],
        "Overall correctness":
            fresh["overall_correctness"],
        "Refusal recall":
            fresh["refusal_recall"],
    })

    df = pd.DataFrame(internal_rows)

    st.markdown("#### Internal experimental evidence")

    fig = px.bar(
        df,
        x="Experiment",
        y="Answerable accuracy",
        text_auto=".1%",
        color_discrete_sequence=["#087F8C"]
    )

    fig.update_yaxes(
        tickformat=".0%",
        range=[0, 1.12]
    )

    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=15, b=10)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.dataframe(
        df.style.format({
            "Answerable accuracy": "{:.1%}",
            "Overall correctness": "{:.1%}",
            "Refusal recall": "{:.1%}",
        }),
        hide_index=True,
        use_container_width=True
    )

    st.info(
        "Retrieval enrichment alone did not improve "
        "end-to-end answers. Field-path incompatibility "
        "caused supported claims to be rejected. "
        "Canonical field normalization recovered "
        "these failures."
    )

    st.markdown("#### Scientific evidence verification")

    a, b, c = st.columns(3)

    a.metric(
        "NLI baseline answer rate",
        f"{baseline['answered']}/"
        f"{baseline['answerable']}"
    )

    b.metric(
        "Hybrid verification answer rate",
        f"{hybrid['answered']}/"
        f"{hybrid['answerable']}"
    )

    c.metric(
        "Hybrid correct refusals",
        f"{hybrid['refused']}/"
        f"{hybrid['unanswerable']}"
    )

    st.caption(
        "Scientific results measure answerability "
        "agreement on curated questions. They do not "
        "establish independent factual accuracy "
        "or clinical validity."
    )

    with st.expander("Scientific evaluation details"):

        st.json({
            "NLI baseline": baseline,
            "Hybrid verification": hybrid
        })

    st.caption(
        "Source: frozen experimental artifacts. "
        "No live LLM calls are made to render these results."
    )
