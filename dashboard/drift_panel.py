import json
from pathlib import Path

import pandas as pd
import streamlit as st

from src.audit import log_event


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "artifacts/drift"


def render_drift_panel():

    st.subheader("Statistical Drift Monitoring")

    st.caption(
        "Controlled batch-level experiments on "
        "PatchCamelyon. Research use only."
    )

    path = OUT / "drift_results.json"

    if not path.exists():
        st.info("Drift evaluation artifacts unavailable.")
        return

    data = json.loads(path.read_text())
    results = data["results"]

    corruptions = [
        "blur", "bright", "dark",
        "color_shift", "noise", "blank"
    ]

    detected = sum(
        results[name]["status"] == "DRIFT"
        for name in corruptions
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Reference patches",
        data["reference_samples"]
    )

    c2.metric(
        "Corruptions detected",
        f"{detected}/{len(corruptions)}"
    )

    c3.metric(
        "Clean drift alerts",
        f"{data['clean_drift_alerts']}/"
        f"{data['clean_batches']}"
    )

    c4.metric(
        "Clean warnings",
        f"{data['clean_warning_alerts']}/"
        f"{data['clean_batches']}"
    )

    st.markdown("#### Inspect a monitoring scenario")

    scenario = st.selectbox(
        "Experimental batch",
        list(results),
        index=list(results).index("color_shift"),
        key="drift_scenario"
    )

    result = results[scenario]

    status = result["status"]

    message = (
        f"{status}: {scenario} — "
        f"{len(result['drifted_features'])}/7 "
        "features drifted."
    )

    if status == "DRIFT":
        st.error(message)
    elif status == "WARNING":
        st.warning(message)
    else:
        st.success(message)

    a, b, c = st.columns(3)

    a.metric(
        "Batch size",
        result["current_samples"]
    )

    b.metric(
        "Maximum PSI",
        f"{max(v['psi'] for v in result['features'].values()):.3f}"
    )

    c.metric(
        "Quality rejection",
        f"{result['quality_rejection_rate']:.1%}"
    )

    rows = []

    for feature, values in result["features"].items():

        rows.append({
            "Feature": feature,
            "PSI": values["psi"],
            "KS statistic": values["ks_statistic"],
            "Adjusted p-value": values["adjusted_p_value"],
            "Reference mean": values["reference_mean"],
            "Current mean": values["current_mean"],
            "Status": values["status"],
        })

    df = pd.DataFrame(rows)

    st.dataframe(
        df.round(5),
        hide_index=True,
        use_container_width=True
    )

    st.bar_chart(
        df.set_index("Feature")["PSI"]
    )

    if status != "STABLE":

        if st.button(
            "Acknowledge simulated alert",
            key="ack_drift_alert"
        ):

            log_event(
                "PCAM_DRIFT_ALERT_REVIEW",
                {
                    "scenario": scenario,
                    "status": status,
                    "drifted_features":
                        result["drifted_features"],
                    "mode": "controlled_experiment",
                    "action": "ACKNOWLEDGED",
                    "automatic_policy_change": False,
                    "clinical_validation": False,
                }
            )

            st.success(
                "Experimental alert acknowledgement "
                "recorded in the audit trail."
            )

    st.markdown("#### Feature distribution comparison")

    heatmap = OUT / "drift_heatmap.png"

    if heatmap.exists():
        st.image(
            str(heatmap),
            use_container_width=True
        )

    st.markdown("#### Gradual colour drift")

    gradual = OUT / "gradual_drift.png"

    if gradual.exists():
        st.image(
            str(gradual),
            use_container_width=True
        )

    st.info(
        "Drift alerts request human investigation. "
        "They do not automatically retrain the model, "
        "modify thresholds or establish clinical safety."
    )

    with st.expander("Methodology and limitations"):

        st.markdown(
            """
            - Reference: 1,000 validation patches.
            - Incoming batch: 200 test patches.
            - Seven image-level statistical features.
            - PSI with reference-derived quantile bins.
            - KS test with Bonferroni correction.
            - DRIFT: PSI >= 0.25 and adjusted p < 0.05.
            - WARNING: PSI >= 0.10 or adjusted p < 0.05.
            - Four of five clean batches raised warnings.
            - Simulated corruptions, not real hospital drift.
            - Thresholds are not clinically validated.
            """
        )
