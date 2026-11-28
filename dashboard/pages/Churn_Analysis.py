
import streamlit as st
import plotly.express as px
import pandas as pd

from components import load_dataset, page_header, section_header

df = load_dataset()

page_header(
    "Churn Analysis",
    "Discover customer behaviour and patterns associated with churn."
)

if df is None:
    st.error("Dataset not found.")
    st.stop()

churned = df[df["Churn"] == 1]
retained = df[df["Churn"] == 0]

c1, c2, c3 = st.columns(3)
c1.metric("Churned Customers", f"{len(churned):,}")
c2.metric("Retained Customers", f"{len(retained):,}")
c3.metric("Churn Rate", f"{len(churned) / len(df) * 100:.2f}%")

st.markdown("---")

section_header("Customer Behaviour", "Compare the behaviour of churned and retained customers.")

# Tenure
if "Tenure" in df.columns:
    tenure = df.groupby("Churn")["Tenure"].mean().reset_index()
    tenure["Status"] = tenure["Churn"].map({0: "Retained", 1: "Churned"})

    fig = px.bar(
        tenure,
        x="Status",
        y="Tenure",
        color="Status",
        text_auto=".2f",
        color_discrete_map={"Retained": "#13A89E", "Churned": "#F07878"}
    )
    fig.update_layout(title="Average Tenure by Customer Status", showlegend=False, height=350)
    st.plotly_chart(fig, use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    if "SatisfactionScore" in df.columns:
        satisfaction = df.groupby(["SatisfactionScore", "Churn"]).size().reset_index(name="Customers")
        satisfaction["Status"] = satisfaction["Churn"].map({0: "Retained", 1: "Churned"})

        fig = px.bar(
            satisfaction,
            x="SatisfactionScore",
            y="Customers",
            color="Status",
            barmode="group",
            color_discrete_map={"Retained": "#13A89E", "Churned": "#F07878"}
        )
        fig.update_layout(title="Satisfaction Score and Churn", height=380)
        st.plotly_chart(fig, use_container_width=True)

with col2:
    if "Complain" in df.columns:
        complaints = df.groupby(["Complain", "Churn"]).size().reset_index(name="Customers")
        complaints["Complaint"] = complaints["Complain"].map({0: "No Complaint", 1: "Complaint"})
        complaints["Status"] = complaints["Churn"].map({0: "Retained", 1: "Churned"})

        fig = px.bar(
            complaints,
            x="Complaint",
            y="Customers",
            color="Status",
            barmode="group",
            color_discrete_map={"Retained": "#13A89E", "Churned": "#F07878"}
        )
        fig.update_layout(title="Complaints and Churn", height=380)
        st.plotly_chart(fig, use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    if "DaySinceLastOrder" in df.columns:
        fig = px.box(
            df,
            x="Churn",
            y="DaySinceLastOrder",
            color="Churn",
            color_discrete_map={0: "#13A89E", 1: "#F07878"},
            labels={"Churn": "Churn (0 = Retained, 1 = Churned)"}
        )
        fig.update_layout(title="Days Since Last Order", height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

with col2:
    if "OrderCount" in df.columns:
        fig = px.box(
            df,
            x="Churn",
            y="OrderCount",
            color="Churn",
            color_discrete_map={0: "#13A89E", 1: "#F07878"},
            labels={"Churn": "Churn (0 = Retained, 1 = Churned)"}
        )
        fig.update_layout(title="Order Frequency by Churn Status", height=380, showlegend=False)
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

section_header("Churn Rate by Customer Group", "Compare churn percentages across selected categories.")

category_options = [
    c for c in [
        "Gender",
        "PreferredLoginDevice",
        "PreferredPaymentMode",
        "PreferedOrderCat",
        "MaritalStatus",
        "CityTier"
    ] if c in df.columns
]

if category_options:
    selected = st.selectbox("Choose customer category", category_options)

    grouped = (
        df.groupby(selected)["Churn"]
        .agg(["mean", "count"])
        .reset_index()
    )
    grouped["Churn Rate (%)"] = grouped["mean"] * 100

    fig = px.bar(
        grouped,
        x=selected,
        y="Churn Rate (%)",
        color="Churn Rate (%)",
        text_auto=".2f",
        color_continuous_scale="Teal",
        hover_data=["count"]
    )
    fig.update_layout(height=400, yaxis_title="Churn Rate (%)")
    st.plotly_chart(fig, use_container_width=True)
else:
    st.info("No supported categorical columns were found.")
