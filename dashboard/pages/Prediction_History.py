import streamlit as st
import pandas as pd
import plotly.express as px

from components import page_header, api_get

page_header(
    "Prediction History",
    "Review customer churn predictions stored in your MongoDB database."
)

if st.button("Refresh Prediction History"):
    st.rerun()

with st.spinner("Fetching saved predictions..."):
    result = api_get("/predictions/")

if result is None:
    st.error(
        "Could not retrieve prediction history. "
        "Check that FastAPI and MongoDB are running."
    )
    st.stop()

predictions = result.get("predictions", [])
total = result.get("total_predictions", len(predictions))

st.markdown("### Prediction Summary")

if predictions:
    history = pd.DataFrame(predictions)

    high = (
        int((history["risk_level"] == "High").sum())
        if "risk_level" in history.columns else 0
    )

    medium = (
        int((history["risk_level"] == "Medium").sum())
        if "risk_level" in history.columns else 0
    )

    low = (
        int((history["risk_level"] == "Low").sum())
        if "risk_level" in history.columns else 0
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Total Predictions", total)
    c2.metric("High Risk", high)
    c3.metric("Medium Risk", medium)
    c4.metric("Low Risk", low)

    st.markdown("---")

    st.markdown("### Saved Customer Predictions")

    display_columns = [
        "CustomerID",
        "model_used",
        "churn_status",
        "churn_percentage",
        "risk_level",
        "created_at"
    ]

    available_columns = [
        column for column in display_columns
        if column in history.columns
    ]

    # Filters
    col1, col2 = st.columns(2)

    with col1:
        risk_filter = st.selectbox(
            "Filter by risk",
            ["All", "High", "Medium", "Low"]
        )

    with col2:
        status_filter = st.selectbox(
            "Filter by prediction",
            ["All", "Likely to Churn", "Not Likely to Churn"]
        )

    filtered = history.copy()

    if risk_filter != "All" and "risk_level" in filtered.columns:
        filtered = filtered[
            filtered["risk_level"] == risk_filter
        ]

    if status_filter != "All" and "churn_status" in filtered.columns:
        filtered = filtered[
            filtered["churn_status"] == status_filter
        ]

    st.caption(f"Showing {len(filtered)} of {total} predictions")

    st.dataframe(
        filtered[available_columns],
        use_container_width=True,
        height=400
    )

    st.markdown("---")
    st.markdown("### View Individual Prediction Explanation")

    if not filtered.empty:
        selected_index = st.selectbox(
            "Select a customer ID",
            filtered.index,
            format_func=lambda index: (
                f"Customer {filtered.loc[index].get('CustomerID', 'Unknown')} "
                f"— {filtered.loc[index].get('risk_level', 'Unknown')} Risk"
            )
        )

        selected_customer = history.loc[selected_index]

        st.markdown("#### Contributing Factors")

        factors = selected_customer.get(
            "contributing_factors",
            []
        )

        if isinstance(factors, list) and factors:
            st.dataframe(
                pd.DataFrame(factors),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.info("No contributing factors saved for this prediction.")

        st.markdown("#### Retention Recommendations")

        recommendations = selected_customer.get(
            "recommendations",
            []
        )

        if isinstance(recommendations, list) and recommendations:
            for item in recommendations:
                st.markdown(
                    f"**{item.get('title', 'Retention Action')}**"
                )
                st.write(
                    f"Factor: {item.get('factor', '')}"
                )
                st.write(
                    f"Reason: {item.get('reason', '')}"
                )
                st.write(
                    f"Action: {item.get('action', '')}"
                )
                st.markdown("---")
        else:
            st.info(
                "No individual retention recommendations were saved "
                "for this prediction."
            )

    st.download_button(
        "Download Prediction Records",
        data=filtered.to_csv(index=False).encode("utf-8"),
        file_name="prediction_history.csv",
        mime="text/csv"
    )

    st.markdown("---")

    if "risk_level" in history.columns:
        st.markdown("### Risk Distribution")

        risk_counts = (
            history["risk_level"]
            .value_counts()
            .reindex(["High", "Medium", "Low"], fill_value=0)
            .reset_index()
        )

        risk_counts.columns = ["Risk Level", "Predictions"]

        fig = px.pie(
            risk_counts,
            names="Risk Level",
            values="Predictions",
            hole=0.58,
            color="Risk Level",
            color_discrete_map={
                "High": "#E76F6F",
                "Medium": "#E7AD55",
                "Low": "#13A89E"
            }
        )

        fig.update_layout(height=370)

        st.plotly_chart(fig, use_container_width=True)

else:
    st.metric("Total Predictions", 0)

    st.info(
        "No predictions have been saved yet. "
        "Go to the Churn Prediction page and submit a customer."
    )