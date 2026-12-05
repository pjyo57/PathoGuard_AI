from pathlib import Path

import streamlit as st


ROOT = Path(__file__).resolve().parents[1]


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root {
          --navy: #10263d;
          --navy-2: #173a55;
          --teal: #087f8c;
          --teal-light: #e9f5f5;
          --border: #dfe7ef;
          --text: #18324a;
          --muted: #65788a;
          --surface: #ffffff;
          --canvas: #f4f7fa;
          --amber: #b7791f;
          --red: #b83a4b;
        }
        .stApp { background: var(--canvas); color: var(--text); }
        [data-testid="stHeader"] { background: transparent; }
        [data-testid="stSidebar"] {
          background: var(--navy);
          border-right: 0;
        }
        [data-testid="stSidebar"] * { color: #d9e7ef; }
        [data-testid="stSidebar"] [role="radiogroup"] label {
          border-radius: 8px;
          padding: 8px 10px;
          margin: 2px 0;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:has(input:checked) {
          background: #1b455d;
          color: #fff;
        }
        [data-testid="stSidebar"] [role="radiogroup"] label:focus-within,
        button:focus-visible,
        input:focus-visible {
          outline: 2px solid #2ba8b5;
          outline-offset: 2px;
        }
        .block-container { max-width: 1480px; padding: 1.4rem 2rem 3rem; }
        h1, h2, h3 { color: var(--navy); letter-spacing: -0.02em; }
        h1 { font-size: 2rem; }
        h2 { font-size: 1.35rem; }
        h3 { font-size: 1.05rem; }
        [data-testid="stMetric"] {
          background: var(--surface);
          border: 1px solid var(--border);
          border-radius: 10px;
          padding: 14px 16px;
          box-shadow: 0 2px 8px rgba(16,38,61,.035);
        }
        [data-testid="stMetricValue"] { color: var(--teal); font-size: 1.55rem; }
        [data-testid="stMetricLabel"] { color: var(--muted); }
        .stButton button, .stDownloadButton button {
          border-radius: 7px;
          border: 1px solid #b7c9d6;
          color: var(--navy);
          font-weight: 650;
        }
        .stButton button[kind="primary"] {
          background: var(--teal);
          border-color: var(--teal);
          color: white;
        }
        [data-testid="stAlert"] { border-radius: 8px; }
        .stTabs [data-baseweb="tab-list"] { gap: 4px; }
        .pg-brand {
          height: 58px;
          display:flex;
          align-items:center;
          gap:12px;
          border-bottom:1px solid rgba(255,255,255,.12);
          margin-bottom:14px;
        }
        .pg-mark {
          width:40px; height:40px; border-radius:9px;
          background:#087f8c; color:white; display:flex;
          align-items:center; justify-content:center;
          font-size:15px; font-weight:850;
        }
        .pg-brand-name { color:white; font-weight:800; font-size:22px; line-height:1.05; }
        .pg-brand-sub { color:#a9c0cf; font-size:12px; margin-top:4px; }
        .pg-team {
          border-top:1px solid rgba(255,255,255,.12);
          margin-top:12px;
          padding-top:12px;
          color:#d9e7ef;
          font-size:12px;
          line-height:1.65;
        }
        .pg-team-title {
          color:#99c6d3;
          font-size:9px;
          font-weight:800;
          letter-spacing:1.5px;
          margin-bottom:4px;
        }
        .pg-team-advisor {
          color:#a9c0cf;
          font-size:11px;
          margin-top:5px;
        }
        .pg-page-head {
          background:white;
          border:1px solid var(--border);
          border-left:4px solid var(--teal);
          border-radius:8px;
          padding:14px 18px;
          margin-bottom:16px;
        }
        .pg-page-head h1 { margin:0 0 4px 0; }
        .pg-page-head p { margin:0; color:var(--muted); }
        .pg-status {
          display:inline-flex; align-items:center; gap:7px;
          border:1px solid var(--border); border-radius:999px;
          background:white; padding:5px 9px; font-size:.78rem;
          color:var(--muted);
        }
        .pg-dot { width:7px; height:7px; border-radius:50%; background:#7aa66b; }
        .pg-section {
          background:white;
          border:1px solid var(--border);
          border-radius:9px;
          padding:16px;
          margin-bottom:12px;
        }
        .pg-caption { color:var(--muted); font-size:.82rem; }
        .pg-safety { color:var(--amber); }
        </style>
        """,
        unsafe_allow_html=True,
    )
