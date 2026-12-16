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

    .stApp {
        background-color: #F4F7FB;
        color: #172B4D;
    }

    .block-container {
        max-width: 1500px;
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Sidebar */
    [data-testid="stSidebar"] {
        background: linear-gradient(
            180deg,
            #101D35 0%,
            #172B4D 100%
        );
        border-right: 1px solid #263C5A;
    }

    [data-testid="stSidebar"] * {
        color: #F3F6FC;
    }

    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        color: #C4D0E0;
    }

    [data-testid="stSidebar"] [data-testid="stRadio"] label {
        color: #F3F6FC !important;
    }

    /* Main headings */
    h1 {
        color: #172B4D !important;
        font-size: 2.1rem !important;
        font-weight: 800 !important;
    }

    h2, h3, h4 {
        color: #203858 !important;
        font-weight: 700 !important;
    }

    p, label {
        color: #52647D;
    }

    /* Metric cards */
    [data-testid="stMetric"] {
        background: #FFFFFF;
        border: 1px solid #E3EAF2;
        border-radius: 15px;
        padding: 20px;
        box-shadow: 0 4px 15px rgba(23, 43, 77, 0.05);
    }

    [data-testid="stMetricLabel"] {
        color: #64748B !important;
        font-size: 14px;
    }

    [data-testid="stMetricValue"] {
        color: #172B4D !important;
        font-weight: 800;
    }

    /* Buttons */
    .stButton > button,
    .stFormSubmitButton > button {
        background-color: #087F8C;
        color: white !important;
        border: none;
        border-radius: 9px;
        padding: 9px 18px;
        font-weight: 600;
    }

    .stButton > button:hover,
    .stFormSubmitButton > button:hover {
        background-color: #066773;
        color: white !important;
    }

    /* Download buttons */
    .stDownloadButton > button {
        background-color: #172B4D;
        color: white !important;
        border: none;
        border-radius: 9px;
        font-weight: 600;
    }

    .stDownloadButton > button:hover {
        background-color: #087F8C;
    }

    /* Inputs */
    input, textarea {
        border-radius: 8px !important;
    }

    /* Containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background: #FFFFFF;
        border: 1px solid #E3EAF2;
        border-radius: 14px;
    }

    /* Tables */
    [data-testid="stDataFrame"] {
        border: 1px solid #E3EAF2;
        border-radius: 10px;
    }

    /* Tabs */
    button[data-baseweb="tab"] {
        color: #52647D;
        font-weight: 600;
    }

    button[data-baseweb="tab"][aria-selected="true"] {
        color: #087F8C;
    }

    /* Expanders */
    [data-testid="stExpander"] {
        border: 1px solid #E3EAF2;
        border-radius: 10px;
        background: #FFFFFF;
    }

    hr {
        border-color: #E3EAF2;
    }

    #MainMenu, footer {
        visibility: hidden;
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