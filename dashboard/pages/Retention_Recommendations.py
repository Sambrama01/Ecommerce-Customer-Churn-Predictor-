
import streamlit as st
import pandas as pd
import plotly.express as px

from components import (
    load_dataset,
    page_header,
    section_header,
    api_get
)


df = load_dataset()

page_header(
    "Retention Recommendations",
    "Customer-specific retention actions based on churn risk and SHAP explanations."
)

if st.button("Refresh Recommendations"):
    st.rerun()

with st.spinner("Fetching customer recommendations..."):
    result = api_get("/predictions/")

if result is None:
    st.error(
        "Could not retrieve saved predictions. "
        "Check that FastAPI and MongoDB are running."
    )
    st.stop()

predictions = result.get("predictions", [])

# Only Medium- and High-risk customers need individual actions.
at_risk_customers = [
    item for item in predictions
    if item.get("risk_level") in ["High", "Medium"]
]

high_count = sum(
    item.get("risk_level") == "High"
    for item in at_risk_customers
)

medium_count = sum(
    item.get("risk_level") == "Medium"
    for item in at_risk_customers
)

st.markdown("### Customer Retention Overview")

c1, c2, c3 = st.columns(3)

c1.metric("Customers Requiring Attention", len(at_risk_customers))
c2.metric("High Risk", high_count)
c3.metric("Medium Risk", medium_count)

st.markdown("---")

section_header(
    "Individual Customer Recommendations",
    "Actions are generated from each customer's positive SHAP contributions and actual input values."
)

if not at_risk_customers:
    st.success(
        "No Medium- or High-risk customer predictions are currently "
        "available. Individual retention recommendations will appear "
        "here when customers are predicted with Medium or High risk."
    )

else:
    for index, customer in enumerate(at_risk_customers):

        customer_id = customer.get(
            "CustomerID",
            "Not available"
        )

        risk = customer.get("risk_level", "Unknown")

        probability = customer.get(
            "churn_percentage",
            0
        )

        factors = customer.get(
            "contributing_factors",
            []
        )

        recommendations = customer.get(
            "recommendations",
            []
        )

        risk_icon = "🔴" if risk == "High" else "🟠"

        with st.expander(
            f"{risk_icon} Customer ID: {customer_id} | "
            f"{risk} Risk | {probability}% churn probability",
            expanded=(index == 0)
        ):

            col1, col2, col3 = st.columns(3)

            col1.metric("Customer ID", customer_id)
            col2.metric("Risk Level", risk)
            col3.metric("Churn Probability", f"{probability}%")

            st.markdown("#### Factors Contributing to Churn Prediction")

            if factors:
                factor_df = pd.DataFrame(factors)

                if "shap_value" in factor_df.columns:
                    factor_df["shap_value"] = factor_df[
                        "shap_value"
                    ].round(4)

                st.dataframe(
                    factor_df,
                    use_container_width=True,
                    hide_index=True
                )
            else:
                st.info(
                    "No positive SHAP contributions were returned "
                    "for this customer."
                )

            st.markdown("#### Recommended Retention Actions")

            if recommendations:

                for recommendation in recommendations:

                    st.markdown(
                        f"**{recommendation.get('title', 'Retention Action')}**"
                    )

                    st.write(
                        f"**Relevant factor:** "
                        f"{recommendation.get('factor', 'Not specified')}"
                    )

                    st.write(
                        f"**Why this is recommended:** "
                        f"{recommendation.get('reason', '')}"
                    )

                    if risk == "High":
                        st.error(
                            f"**Priority action:** "
                            f"{recommendation.get('action', '')}"
                        )
                    else:
                        st.info(
                            f"**Preventive action:** "
                            f"{recommendation.get('action', '')}"
                        )

                    st.markdown("---")

            else:
                st.info(
                    "SHAP did not identify a positive churn-contributing "
                    "factor that matches the current retention action rules. "
                    "Review the contributing factors before choosing an action."
                )

            st.caption(
                f"Prediction ID: {customer.get('_id', 'Not available')}"
            )

st.markdown("---")

# Keep the original dataset-level insights.
section_header(
    "Insights from Your Dataset",
    "These observations are calculated from the historical customer records."
)

if df is None:
    st.warning("Historical dataset not found. Dataset insights are unavailable.")

else:

    if "Complain" in df.columns and "Churn" in df.columns:

        complaint_rates = (
            df.groupby("Complain")["Churn"]
            .agg(["mean", "count"])
            .reset_index()
        )

        complaint_rates["Group"] = complaint_rates[
            "Complain"
        ].map({
            0: "No Complaint",
            1: "Complaint"
        })

        complaint_rates["Churn Rate (%)"] = (
            complaint_rates["mean"] * 100
        )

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

        fig.update_layout(
            showlegend=False,
            height=350
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        st.dataframe(
            complaint_rates[
                ["Group", "count", "Churn Rate (%)"]
            ].rename(
                columns={"count": "Customers"}
            ),
            use_container_width=True,
            hide_index=True
        )

    if "SatisfactionScore" in df.columns and "Churn" in df.columns:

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

        st.plotly_chart(
            fig,
            use_container_width=True
        )

st.caption(
    "Individual recommendations use SHAP contributions to identify "
    "features influencing the model's prediction. These are model "
    "explanations, not proof of real-world causes of churn."
)
