
import streamlit as st
import plotly.express as px
import pandas as pd

from components import (
    load_dataset,
    page_header,
    section_header,
    backend_connected
)

df = load_dataset()

page_header(
    "Business Overview",
    "A complete snapshot of customer activity, retention and churn performance."
)

if df is None:
    st.error("Dataset not found. Check your data folder.")
    st.stop()

total = len(df)
churned = int((df["Churn"] == 1).sum())
retained = int((df["Churn"] == 0).sum())
rate = churned / total * 100 if total else 0

# Welcome and backend status
col1, col2 = st.columns([3, 1])

with col1:
    st.markdown("### Welcome to ChurnIQ")
    st.caption("Your customer retention intelligence workspace.")

with col2:
    if backend_connected():
        st.success("API connected")
    else:
        st.warning("API disconnected")

st.markdown("")

# KPI cards
c1, c2, c3, c4 = st.columns(4)

c1.metric("Total Customers", f"{total:,}")
c2.metric("Churned Customers", f"{churned:,}")
c3.metric("Retained Customers", f"{retained:,}")
c4.metric("Overall Churn Rate", f"{rate:.2f}%")

st.markdown("---")

left, right = st.columns([1, 1])

with left:
    section_header("Customer Retention Mix", "Share of retained and churned customers.")

    fig = px.pie(
        names=["Retained", "Churned"],
        values=[retained, churned],
        hole=0.68,
        color=["Retained", "Churned"],
        color_discrete_map={
            "Retained": "#13A89E",
            "Churned": "#F07878"
        }
    )

    fig.update_traces(
        textinfo="percent+label",
        textfont_size=13
    )

    fig.update_layout(
        height=360,
        showlegend=False,
        margin=dict(t=15, b=15, l=10, r=10)
    )

    st.plotly_chart(fig, use_container_width=True)

with right:
    section_header("Customer Distribution", "Number of customers in each group.")

    distribution = pd.DataFrame({
        "Customer Group": ["Retained", "Churned"],
        "Customers": [retained, churned]
    })

    fig = px.bar(
        distribution,
        x="Customer Group",
        y="Customers",
        color="Customer Group",
        text="Customers",
        color_discrete_map={
            "Retained": "#13A89E",
            "Churned": "#F07878"
        }
    )

    fig.update_layout(
        height=360,
        showlegend=False,
        margin=dict(t=15, b=15),
        yaxis_title="Number of customers"
    )

    st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

section_header("Dataset Health", "Quick checks on the historical dataset.")

a, b, c, d = st.columns(4)

a.metric("Attributes", df.shape[1])
b.metric("Missing Values", int(df.isnull().sum().sum()))
c.metric("Duplicate Rows", int(df.duplicated().sum()))
d.metric("Churn Share", f"{rate:.2f}%")

with st.expander("Preview customer dataset"):
    st.dataframe(df.head(15), use_container_width=True)

st.caption("ChurnIQ · E-Commerce Customer Churn Predictor")
