import os
import streamlit as st
import pandas as pd
import requests

from pathlib import Path


# =========================================================
# PROJECT PATHS
# =========================================================

ROOT_DIR = Path(__file__).resolve().parents[1]

DATA_DIR = ROOT_DIR / "data"
RESULTS_DIR = ROOT_DIR / "results"
PLOTS_DIR = RESULTS_DIR / "plots"

API_URL = str(
    st.secrets.get(
        "API_URL",
        os.getenv("API_URL", "http://127.0.0.1:8000")
    )
).rstrip("/")

DATA_FILES = [
    DATA_DIR / "cleaned_churn_data.csv",
    DATA_DIR / "cleaned_ecommerce_data.csv",
    DATA_DIR / "ecommerce_churn.csv"
]


# =========================================================
# APPLICATION THEME
# =========================================================

def apply_theme():

    st.markdown("""
    <style>

    :root {
        --churn-ink: #172B4D;
        --churn-muted: #60718A;
        --churn-teal: #087F8C;
        --churn-teal-dark: #066773;
        --churn-border: #E1E9F2;
        --churn-surface: #FFFFFF;
        --churn-shadow: 0 8px 24px rgba(23, 43, 77, 0.07);
        color-scheme: only light;
    }

    html {
        scroll-behavior: smooth;
    }

    .stApp {
        background:
            radial-gradient(ellipse at 82% 0%, rgba(8, 127, 140, 0.055), transparent 34%),
            #F4F7FB;
        color: var(--churn-ink);
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2.25rem;
        padding-bottom: 3.5rem;
        animation: churn-page-enter 280ms ease-out both;
    }

    @keyframes churn-page-enter {
        from {
            opacity: 0;
            transform: translateY(7px);
        }
        to {
            opacity: 1;
            transform: translateY(0);
        }
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #10213B 0%,
            #172B4D 56%,
            #1A3452 100%
        );
        border-right: 1px solid rgba(226, 236, 248, 0.12);
        box-shadow: 6px 0 24px rgba(16, 29, 53, 0.08);
    }

    [data-testid="stSidebar"] * {
        color: #F3F6FC;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #C7D4E5;
    }

    [data-testid="stSidebarNav"] a {
        position: relative;
        margin: 3px 8px;
        padding: 0.62rem 0.8rem;
        border: 1px solid transparent;
        border-radius: 10px;
        color: #DCE6F2 !important;
        transition: background-color 160ms ease, border-color 160ms ease,
            color 160ms ease, transform 160ms ease, box-shadow 160ms ease;
    }

    [data-testid="stSidebarNav"] a:hover {
        background: rgba(224, 239, 248, 0.10);
        border-color: rgba(224, 239, 248, 0.12);
        color: #FFFFFF !important;
        transform: translateX(2px);
    }

    [data-testid="stSidebarNav"] a[aria-current="page"] {
        background: linear-gradient(100deg, rgba(8, 127, 140, 0.34), rgba(8, 127, 140, 0.16));
        border-color: rgba(103, 216, 218, 0.24);
        box-shadow: inset 3px 0 0 #53C5C6, 0 4px 14px rgba(0, 0, 0, 0.10);
        color: #FFFFFF !important;
        font-weight: 700;
    }

    [data-testid="stSidebarNav"] a:focus-visible {
        outline: 2px solid #8CE1DD;
        outline-offset: 2px;
    }

    /* Main headings */
    h1 {
        color: var(--churn-ink) !important;
        font-size: clamp(1.8rem, 3vw, 2.25rem) !important;
        font-weight: 800 !important;
        letter-spacing: -0.035em;
        line-height: 1.18 !important;
    }

    h2, h3, h4 {
        color: #203858 !important;
        font-weight: 700 !important;
        letter-spacing: -0.02em;
    }

    p, label, [data-testid="stCaptionContainer"] {
        color: var(--churn-muted);
    }

    [data-testid="stCaptionContainer"] {
        line-height: 1.55;
    }

    /* Gentle transitions between Streamlit reruns and page changes */
    [data-testid="stMainBlockContainer"] {
        animation: churn-page-enter 280ms ease-out both;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: var(--churn-surface);
        border: 1px solid var(--churn-border);
        border-radius: 16px;
        padding: 19px 21px;
        box-shadow: 0 4px 15px rgba(23, 43, 77, 0.045);
        transition: transform 180ms ease, box-shadow 180ms ease, border-color 180ms ease;
    }

    [data-testid="stMetric"]:hover {
        border-color: #C8D9E7;
        box-shadow: var(--churn-shadow);
        transform: translateY(-2px);
    }

    [data-testid="stMetricLabel"] {
        color: #60718A !important;
        font-size: 14px;
    }

    [data-testid="stMetricValue"] {
        color: var(--churn-ink) !important;
        font-weight: 800;
    }

    /* Buttons */
    .stButton > button,
    .stFormSubmitButton > button {
        background: linear-gradient(135deg, #087F8C, #096C7A);
        color: #FFFFFF !important;
        border: 1px solid #087F8C;
        border-radius: 10px;
        min-height: 2.65rem;
        padding: 0.55rem 1.05rem;
        font-weight: 700;
        box-shadow: 0 3px 9px rgba(8, 127, 140, 0.16);
        transition: background 160ms ease, border-color 160ms ease,
            box-shadow 160ms ease, transform 160ms ease, filter 160ms ease;
    }

    .stButton > button *,
    .stFormSubmitButton > button * {
        color: #FFFFFF !important;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background: linear-gradient(135deg, #066773, #075764);
        border-color: #075764;
        color: #FFFFFF !important;
        box-shadow: 0 6px 14px rgba(8, 127, 140, 0.24);
        transform: translateY(-1px);
    }

    .stButton > button:active,
    .stFormSubmitButton > button:active {
        box-shadow: 0 2px 5px rgba(8, 127, 140, 0.18);
        transform: translateY(0);
    }

    .stButton > button:focus-visible,
    .stFormSubmitButton > button:focus-visible,
    .stDownloadButton > button:focus-visible {
        outline: 3px solid rgba(8, 127, 140, 0.30);
        outline-offset: 2px;
    }

    .stButton > button:disabled,
    .stFormSubmitButton > button:disabled {
        background: #6C8793;
        border-color: #6C8793;
        color: #FFFFFF !important;
        box-shadow: none;
        opacity: 0.78;
    }

    /* Download buttons */
    .stDownloadButton > button {
        background: #203858;
        color: #FFFFFF !important;
        border: 1px solid #203858;
        border-radius: 10px;
        min-height: 2.65rem;
        font-weight: 700;
        transition: background 160ms ease, box-shadow 160ms ease, transform 160ms ease;
    }

    .stDownloadButton > button:hover {
        background: #087F8C;
        border-color: #087F8C;
        color: #FFFFFF !important;
        box-shadow: 0 6px 14px rgba(23, 43, 77, 0.18);
        transform: translateY(-1px);
    }

    /* Inputs */
    input:not([type="checkbox"]):not([type="radio"]):not([type="range"]),
    textarea,
    select,
    [data-baseweb="input"] > div,
    [data-baseweb="textarea"] > div,
    [data-baseweb="select"] > div,
    [data-testid="stChatInput"] {
        color-scheme: only light !important;
        background-color: #FFFFFF !important;
        color: #000000 !important;
        border-color: #CBD5E1;
        border-radius: 9px !important;
    }

    input:not([type="checkbox"]):not([type="radio"]):not([type="range"]),
    textarea,
    select {
        -webkit-text-fill-color: #000000 !important;
    }

    html body [data-testid="stChatInput"] textarea {
        color-scheme: only light !important;
        background-color: #FFFFFF !important;
        color: #000000 !important;
        -webkit-text-fill-color: #000000 !important;
    }

    input:not([type="checkbox"]):not([type="radio"]):not([type="range"])::placeholder,
    textarea::placeholder,
    input:not([type="checkbox"]):not([type="radio"]):not([type="range"])::-webkit-input-placeholder,
    textarea::-webkit-input-placeholder,
    html body [data-testid="stChatInput"] textarea::placeholder,
    html body [data-testid="stChatInput"] textarea::-webkit-input-placeholder {
        color: #596579 !important;
        -webkit-text-fill-color: #596579 !important;
        opacity: 1 !important;
    }

    input:not([type="checkbox"]):not([type="radio"]):not([type="range"]):focus,
    textarea:focus,
    select:focus,
    [data-baseweb="input"]:focus-within > div,
    [data-baseweb="textarea"]:focus-within > div,
    [data-baseweb="select"]:focus-within > div,
    [data-testid="stChatInput"]:focus-within {
        border-color: var(--churn-teal) !important;
        box-shadow: 0 0 0 3px rgba(8, 127, 140, 0.18) !important;
        outline: none;
    }

    /* Containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: var(--churn-surface);
        border: 1px solid var(--churn-border);
        border-radius: 15px;
        box-shadow: 0 3px 12px rgba(23, 43, 77, 0.035);
        transition: border-color 180ms ease, box-shadow 180ms ease;
    }

    [data-testid="stExpander"] {
        background: var(--churn-surface);
        border: 1px solid var(--churn-border);
        border-radius: 12px;
        transition: border-color 160ms ease, box-shadow 160ms ease;
    }

    [data-testid="stExpander"]:hover {
        border-color: #C8D9E7;
        box-shadow: 0 4px 14px rgba(23, 43, 77, 0.055);
    }

    [data-testid="stChatMessage"] {
        border: 1px solid rgba(225, 233, 242, 0.9);
        border-radius: 14px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.65rem;
        background: rgba(255, 255, 255, 0.82);
    }

    /* Tables */
    [data-testid="stDataFrame"] {
        border: 1px solid var(--churn-border);
        border-radius: 12px;
        overflow: hidden;
        box-shadow: 0 3px 12px rgba(23, 43, 77, 0.035);
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #52647D !important;
        font-weight: 600;
        transition: color 150ms ease, background-color 150ms ease;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #087F8C !important;
    }

    button[data-baseweb="tab"]:hover {
        color: #066773 !important;
        background: rgba(8, 127, 140, 0.06);
    }

    hr {
        border-color: var(--churn-border);
    }

    #MainMenu, footer {
        visibility: hidden;
    }

    @media (prefers-reduced-motion: reduce) {
        *, *::before, *::after {
            scroll-behavior: auto !important;
            animation-duration: 0.01ms !important;
            animation-iteration-count: 1 !important;
            transition-duration: 0.01ms !important;
        }
    }

    </style>
    """, unsafe_allow_html=True)


# =========================================================
# HTML DESCRIPTION RENDERER
# =========================================================

def render_description(description):

    st.markdown(
        f"""
        <div style="
            font-size: 14px;
            color: #718096;
            margin-top: 8px;
            line-height: 1.6;
        ">
            {description}
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# DATASET LOADING
# =========================================================

@st.cache_data
def load_dataset():

    for file_path in DATA_FILES:

        if file_path.exists():

            data = pd.read_csv(file_path)

            if "Churn" in data.columns:

                if data["Churn"].dtype == "object":

                    mapping = {
                        "yes": 1,
                        "no": 0,
                        "1": 1,
                        "0": 0,
                        "true": 1,
                        "false": 0
                    }

                    data["Churn"] = (
                        data["Churn"]
                        .astype(str)
                        .str.strip()
                        .str.lower()
                        .map(mapping)
                    )

                data = data.dropna(subset=["Churn"]).copy()
                data["Churn"] = data["Churn"].astype(int)

            return data

    return None


# =========================================================
# LOAD RESULT FILES
# =========================================================

@st.cache_data
def load_result_csv(filename):

    file_path = RESULTS_DIR / filename

    if file_path.exists():
        return pd.read_csv(file_path)

    return None


# =========================================================
# API FUNCTIONS
# =========================================================

def api_get(endpoint):

    try:

        response = requests.get(
            f"{API_URL}{endpoint}",
            timeout=90
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.RequestException:
        return None


def api_post(endpoint, payload):

    try:

        response = requests.post(
            f"{API_URL}{endpoint}",
            json=payload,
            timeout=20
        )

        response.raise_for_status()

        return response.json()

    except requests.exceptions.HTTPError:

        try:
            return {
                "error": response.json().get(
                    "detail",
                    "Request failed"
                )
            }

        except Exception:
            return {"error": "Request failed"}

    except requests.exceptions.RequestException as error:

        return {"error": str(error)}


# =========================================================
# COMMON PAGE HEADER
# =========================================================

def page_header(title, subtitle):

    st.title(title)

    if subtitle:
        st.caption(subtitle)

    st.divider()


# =========================================================
# COMMON SECTION HEADER
# =========================================================

def section_header(title, subtitle=None):

    st.subheader(title)

    if subtitle:
        st.caption(subtitle)


# =========================================================
# BACKEND STATUS
# =========================================================

def backend_connected():

    result = api_get("/health")

    return (
        result is not None
        and result.get("status") == "success"
    )


# =========================================================
# DOWNLOAD DATAFRAME
# =========================================================

def download_csv(data, filename, label="Download CSV"):

    st.download_button(
        label=label,
        data=data.to_csv(index=False).encode("utf-8"),
        file_name=filename,
        mime="text/csv"
    )