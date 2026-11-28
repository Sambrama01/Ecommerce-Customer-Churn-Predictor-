
import streamlit as st
import plotly.express as px

from components import (
    page_header,
    section_header,
    load_result_csv
)

page_header(
    "Model Comparison",
    "Compare the three machine learning algorithms trained for churn prediction."
)

model_df = load_result_csv("model_comparison.csv")

if model_df is None:
    model_df = load_result_csv("evaluation_metrics.csv")

if model_df is None:
    st.warning("Model results not found. Run your training and evaluation scripts first.")
    st.stop()

# Normalise common column names
if "Algorithm" in model_df.columns and "Model" not in model_df.columns:
    model_df = model_df.rename(columns={"Algorithm": "Model"})

required = ["Model", "Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
missing = [c for c in required if c not in model_df.columns]

if missing:
    st.error(f"Missing columns in model results: {', '.join(missing)}")
    st.dataframe(model_df, use_container_width=True)
    st.stop()

section_header("Performance Summary", "Metrics calculated from the held-out test dataset.")

st.dataframe(
    model_df[required].sort_values("ROC-AUC", ascending=False).style.format({
        "Accuracy": "{:.4f}",
        "Precision": "{:.4f}",
        "Recall": "{:.4f}",
        "F1 Score": "{:.4f}",
        "ROC-AUC": "{:.4f}"
    }),
    use_container_width=True
)

best = model_df.sort_values("ROC-AUC", ascending=False).iloc[0]

st.success(
    f"Best model by ROC-AUC: {best['Model']} "
    f"({best['ROC-AUC']:.4f})"
)

st.markdown("---")

metric = st.selectbox(
    "Select metric to compare",
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
)

fig = px.bar(
    model_df,
    x="Model",
    y=metric,
    color="Model",
    text_auto=".4f",
    color_discrete_sequence=["#087F8C", "#7295C9", "#16A89E"]
)

fig.update_layout(
    title=f"Algorithm Performance — {metric}",
    yaxis_title=metric,
    yaxis_range=[0, 1.05],
    height=430,
    showlegend=False
)

st.plotly_chart(fig, use_container_width=True)

st.markdown("---")

section_header("All Metrics at a Glance")

long_df = model_df.melt(
    id_vars="Model",
    value_vars=["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"],
    var_name="Metric",
    value_name="Score"
)

fig = px.bar(
    long_df,
    x="Metric",
    y="Score",
    color="Model",
    barmode="group",
    color_discrete_sequence=["#087F8C", "#7295C9", "#16A89E"]
)

fig.update_layout(
    height=430,
    yaxis_range=[0, 1.05]
)

st.plotly_chart(fig, use_container_width=True)

st.caption(
    "The selected model is based on the ROC-AUC metric from the evaluation results."
)
