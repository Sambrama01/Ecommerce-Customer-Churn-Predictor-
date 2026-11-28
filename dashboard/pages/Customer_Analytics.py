
import streamlit as st
import plotly.express as px

from components import (
    load_dataset,
    page_header,
    section_header,
    download_csv
)

df = load_dataset()

page_header(
    "Customer Analytics",
    "Explore customer demographics, preferences and shopping behaviour."
)

if df is None:
    st.error("Dataset not found.")
    st.stop()

# Demographic analysis
section_header("Customer Profile", "Understand the composition of your customer base.")

col1, col2 = st.columns(2)

with col1:
    if "Gender" in df.columns:
        gender = df["Gender"].value_counts().rename_axis("Gender").reset_index(name="Customers")

        fig = px.pie(
            gender,
            names="Gender",
            values="Customers",
            hole=0.55,
            color_discrete_sequence=["#087F8C", "#7B9ACC", "#A8B8CC"]
        )
        fig.update_layout(title="Gender Distribution", height=350)
        st.plotly_chart(fig, use_container_width=True)

with col2:
    if "CityTier" in df.columns:
        city = df["CityTier"].value_counts().sort_index().reset_index()
        city.columns = ["City Tier", "Customers"]

        fig = px.bar(
            city,
            x="City Tier",
            y="Customers",
            text="Customers",
            color="Customers",
            color_continuous_scale="Teal"
        )
        fig.update_layout(title="Customers by City Tier", height=350)
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

section_header("Shopping Preferences", "Explore how customers interact with the platform.")

col1, col2 = st.columns(2)

with col1:
    if "PreferredLoginDevice" in df.columns:
        device = df["PreferredLoginDevice"].value_counts().reset_index()
        device.columns = ["Login Device", "Customers"]

        fig = px.bar(
            device,
            x="Login Device",
            y="Customers",
            color="Login Device",
            text="Customers",
            color_discrete_sequence=["#087F8C", "#7B9ACC", "#A8B8CC"]
        )
        fig.update_layout(title="Preferred Login Device", showlegend=False, height=350)
        st.plotly_chart(fig, use_container_width=True)

with col2:
    if "PreferredPaymentMode" in df.columns:
        payment = df["PreferredPaymentMode"].value_counts().reset_index()
        payment.columns = ["Payment Mode", "Customers"]

        fig = px.bar(
            payment,
            x="Payment Mode",
            y="Customers",
            color="Customers",
            text="Customers",
            color_continuous_scale="Teal"
        )
        fig.update_layout(title="Preferred Payment Methods", height=350)
        st.plotly_chart(fig, use_container_width=True)

col1, col2 = st.columns(2)

with col1:
    if "PreferedOrderCat" in df.columns:
        categories = df["PreferedOrderCat"].value_counts().reset_index()
        categories.columns = ["Order Category", "Customers"]

        fig = px.pie(
            categories,
            names="Order Category",
            values="Customers",
            hole=0.5
        )
        fig.update_layout(title="Preferred Order Categories", height=380)
        st.plotly_chart(fig, use_container_width=True)

with col2:
    if "MaritalStatus" in df.columns:
        marital = df["MaritalStatus"].value_counts().reset_index()
        marital.columns = ["Marital Status", "Customers"]

        fig = px.bar(
            marital,
            x="Marital Status",
            y="Customers",
            color="Marital Status",
            text="Customers",
            color_discrete_sequence=["#087F8C", "#7B9ACC", "#A8B8CC"]
        )
        fig.update_layout(title="Marital Status", showlegend=False, height=380)
        st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

section_header("Customer Data Explorer", "Search and inspect historical customer records.")

if "CustomerID" in df.columns:
    search = st.text_input("Search Customer ID", placeholder="Enter a customer ID")

    filtered = df.copy()

    if search.strip():
        filtered = filtered[
            filtered["CustomerID"].astype(str).str.contains(
                search.strip(), case=False, na=False
            )
        ]

    st.caption(f"Showing {len(filtered):,} matching records")
    st.dataframe(filtered, use_container_width=True, height=350)

    download_csv(filtered, "customer_analytics.csv", "Download filtered data")
else:
    st.dataframe(df, use_container_width=True)
