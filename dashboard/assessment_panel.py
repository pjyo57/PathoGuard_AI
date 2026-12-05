import plotly.graph_objects as go
import streamlit as st


def render_triage_score(score, low, high):

    if score is None:
        return

    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=float(score) * 100,
            number={
                "suffix": "%",
                "valueformat": ".2f",
                "font": {"size": 30},
            },
            gauge={
                "shape": "bullet",
                "axis": {
                    "range": [0, 100],
                    "tickvals": [
                        0, low * 100,
                        high * 100, 100
                    ],
                    "ticksuffix": "%",
                },
                "bar": {
                    "color": "#10263D",
                    "thickness": 0.28,
                },
                "steps": [
                    {
                        "range": [0, low * 100],
                        "color": "#62B6AC",
                    },
                    {
                        "range": [
                            low * 100, high * 100
                        ],
                        "color": "#E9B949",
                    },
                    {
                        "range": [high * 100, 100],
                        "color": "#D88991",
                    },
                ],
            },
        )
    )

    fig.update_layout(
        height=125,
        margin=dict(l=15, r=20, t=15, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        font={"color": "#10263D"},
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
    )

    st.caption(
        f"Routine ≤ {low:.1%} | "
        f"Uncertain between thresholds | "
        f"High priority ≥ {high:.1%}"
    )


def render_safety_pipeline(assessment):

    decision = assessment["decision"]

    contract_ok = decision != "INVALID_INPUT"

    quality = assessment.get("quality") or {}

    quality_ok = quality.get("passed") is True

    inferred = assessment.get(
        "inference_performed"
    ) is True

    calibrated = (
        assessment.get("calibrated_score")
        is not None
    )

    stages = [
        (
            "Input contract",
            "Passed" if contract_ok else "Rejected",
        ),
        (
            "Quality gate",
            "Passed" if quality_ok else (
                "Rejected" if contract_ok
                else "Skipped"
            ),
        ),
        (
            "Inference",
            "Completed" if inferred else "Skipped",
        ),
        (
            "Calibration",
            "Completed" if calibrated else "Skipped",
        ),
        (
            "Triage",
            "Completed" if calibrated else "Skipped",
        ),
    ]

    st.markdown("#### Safety pipeline")

    columns = st.columns(len(stages))

    for column, (name, status) in zip(
        columns, stages
    ):

        with column:

            st.caption(name)

            if status in ("Passed", "Completed"):
                st.success(status)

            elif status == "Rejected":
                st.warning(status)

            else:
                st.info(status)


def render_assessment_summary(assessment):

    decision = assessment["decision"]

    summaries = {
        "ROUTINE_REVIEW": (
            "The patch passed input and quality checks. "
            "Its calibrated score falls within the "
            "routine-review region."
        ),
        "UNCERTAIN_REVIEW": (
            "The patch passed input and quality checks. "
            "Its calibrated score falls between the "
            "operating thresholds. Detailed human "
            "review is recommended."
        ),
        "HIGH_PRIORITY": (
            "The patch passed input and quality checks. "
            "Its calibrated score exceeds or equals "
            "the high-priority threshold."
        ),
        "QUALITY_REVIEW": (
            "The patch failed the image quality gate. "
            "Model inference was blocked and no "
            "classification score was released."
        ),
        "INVALID_INPUT": (
            "The input violated the image contract. "
            "Model inference was blocked."
        ),
    }

    st.write(
        summaries.get(
            decision,
            "Assessment requires further investigation."
        )
    )

    st.caption(
        "Review prioritization only. "
        "Not a patient-level diagnosis."
    )
