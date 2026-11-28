
import streamlit as st
import pandas as pd
import plotly.express as px

from components import load_dataset, page_header, section_header

df = load_dataset()

page_header(
    "Retention Recommendations",
    "Turn customer behaviour insights into practical customer retention strategies."
)

if df is None:
    st.error("Dataset not found.")
    st.stop()

recommendations = [
    {
        "icon": "⭐",
        "title": "Improve Customer Satisfaction",
        "description": "Identify customers reporting low satisfaction and understand the issues affecting their experience.",
        "action": "Collect feedback, resolve complaints quickly and improve support quality."
    },
    {
        "icon": "🛍️",
        "title": "Encourage Repeat Purchases",
        "description": "Customers with low order frequency may benefit from additional engagement.",
        "action": "Offer loyalty points, relevant discounts and repeat-purchase incentives."
    },
    {
        "icon": "📩",
        "title": "Re-engage Inactive Customers",
        "description": "Customers who have not placed an order recently may need attention.",
        "action": "Send personalised reminders and relevant product offers."
    },
    {
        "icon": "🎯",
        "title": "Personalise Shopping Experiences",
        "description": "Customer preferences can help improve product discovery and engagement.",
        "action": "Recommend products based on preferred order categories and shopping behaviour."
    },
    {
        "icon": "🤝",
        "title": "Strengthen Customer Support",
        "description": "Unresolved complaints can negatively affect customer loyalty.",
        "action": "Provide timely responses and proactive complaint resolution."
    }
]

section_header("Recommended Retention Strategies")

for item in recommendations:

    with st.container(border=True):

        col1, col2 = st.columns([1, 12])

        with col1:
            st.markdown(
                f"<div style='font-size:32px;'>{item['icon']}</div>",
                unsafe_allow_html=True
            )

        with col2:
            st.markdown(f"#### {item['title']}")
            st.write(item["description"])
            st.info(f"Suggested action: {item['action']}")

st.markdown("---")

section_header(
    "Insights from Your Dataset",
    "These observations are calculated from the historical customer records."
)

if "Complain" in df.columns:

    complaint_rates = (
        df.groupby("Complain")["Churn"]
        .agg(["mean", "count"])
        .reset_index()
    )

    complaint_rates["Group"] = complaint_rates["Complain"].map({
        0: "No Complaint",
        1: "Complaint"
    })

    complaint_rates["Churn Rate (%)"] = complaint_rates["mean"] * 100

    st.markdown("### Complaint and Churn Relationship")

    fig = px.bar(
        complaint_rates,
        x="Group",
        y="Churn Rate (%)",
        color="Group",
        text_auto=".2f",
        color_discrete_map={
            "No Complaint": "#13A89E",
            "Complaint": "#F07878"
        }
    )

    fig.update_layout(showlegend=False, height=350)
    st.plotly_chart(fig, use_container_width=True)

    st.dataframe(
        complaint_rates[["Group", "count", "Churn Rate (%)"]].rename(
            columns={"count": "Customers"}
        ),
        use_container_width=True
    )

if "SatisfactionScore" in df.columns:

    satisfaction_rates = (
        df.groupby("SatisfactionScore")["Churn"]
        .mean()
        .mul(100)
        .reset_index(name="Churn Rate (%)")
    )

    st.markdown("### Satisfaction and Churn Relationship")

    fig = px.line(
        satisfaction_rates,
        x="SatisfactionScore",
        y="Churn Rate (%)",
        markers=True
    )

    fig.update_traces(
        line=dict(color="#087F8C", width=3),
        marker=dict(size=9)
    )

    fig.update_layout(height=350)
    st.plotly_chart(fig, use_container_width=True)

st.caption(
    "Recommendations are general business suggestions informed by the available dataset. "
    "They are not automatically generated causal conclusions from the model."
)
