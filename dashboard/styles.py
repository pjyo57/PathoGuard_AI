import streamlit as st


def apply_styles():

    st.markdown(
        """
        <style>

        .block-container {
            padding-top: 1rem;
            padding-bottom: 2rem;
            max-width: 1500px;
        }

        [data-testid="stSidebar"] {
            border-right: 1px solid #DFE7EF;
        }

        [data-testid="stMetric"] {
            background: #FFFFFF;
            border: 1px solid #DFE7EF;
            border-radius: 14px;
            padding: 16px;
            box-shadow: 0 2px 8px rgba(16,38,61,0.04);
        }

        [data-testid="stMetricValue"] {
            color: #087F8C;
            font-weight: 700;
        }

        [data-testid="stMetricLabel"] {
            color: #475569;
        }

        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background: #FFFFFF;
            padding: 8px;
            border-radius: 12px;
            border: 1px solid #DFE7EF;
        }

        .stTabs [data-baseweb="tab"] {
            padding: 10px 14px;
            border-radius: 8px;
            font-weight: 500;
        }

        .stTabs [aria-selected="true"] {
            background: #E5F3F3;
            color: #087F8C;
        }

        .stButton button {
            border-radius: 9px;
            font-weight: 600;
        }

        .stDownloadButton button {
            border-radius: 9px;
        }

        .stAlert {
            border-radius: 10px;
        }

        h1, h2, h3 {
            letter-spacing: -0.025em;
        }

        .pg-banner {
            background: linear-gradient(
                115deg, #10263D, #164E63
            );
            color: white;
            padding: 14px 24px;
            border-radius: 16px;
            margin-bottom: 6px;
        }

        .pg-eyebrow {
            color: #99F6E4;
            font-size: 11px;
            letter-spacing: 2px;
            font-weight: 700;
        }

        .pg-subtitle {
            font-size: 15px;
            color: #D9EAF2;
            margin-top: 8px;
        }

        .pg-footer {
            font-size: 12px;
            color: #B6CFDC;
            margin-top: 8px;
        }

        
        [data-testid="stMetric"] {
            min-height: 120px;
            box-sizing: border-box;
        }

        [data-testid="stSidebar"] [data-testid="stMetric"] {
            min-height: 0;
            padding: 10px 14px;
            border-radius: 10px;
        }

        [data-testid="stSidebar"] [data-testid="stMetricValue"] {
            font-size: 1.65rem;
        }

        [data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
            gap: 0.65rem;
        }

        [data-testid="stMetricValue"] {
            font-size: clamp(1.4rem, 2vw, 2rem);
        }

        [data-testid="stMetricLabel"] {
            font-size: 0.85rem;
        }

</style>
        """,
        unsafe_allow_html=True
    )


def render_brand():
    st.html(
        '<div class="pg-banner">'
        '<div class="pg-eyebrow">AI SAFETY &amp; ASSURANCE</div>'
        '<div class="pg-subtitle">Beyond accuracy: safety and evidence grounding for histopathology AI</div>'
        '<div class="pg-footer">AI in Practice · MSAI 2026 · Plaksha University</div>'
        '</div>'
    )


