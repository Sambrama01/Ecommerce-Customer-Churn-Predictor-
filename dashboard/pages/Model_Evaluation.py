
import streamlit as st
from pathlib import Path

from components import (
    ROOT_DIR,
    RESULTS_DIR,
    page_header,
    section_header,
    load_result_csv
)

page_header(
    "Model Evaluation",
    "Review classification metrics and visual evaluation results."
)

metrics = load_result_csv("evaluation_metrics.csv")

if metrics is not None:
    section_header("Evaluation Metrics", "Performance on the test dataset.")
    st.dataframe(metrics, use_container_width=True)
else:
    st.warning("Evaluation metrics CSV was not found.")

st.markdown("---")

section_header("Confusion Matrices", "Inspect correct and incorrect classification results.")

confusion_dir = RESULTS_DIR / "confusion_matrices"

if confusion_dir.exists():
    confusion_images = sorted(
        list(confusion_dir.glob("*.png")) +
        list(confusion_dir.glob("*.jpg"))
    )

    if confusion_images:
        cols = st.columns(2)

        for index, image_path in enumerate(confusion_images):
            with cols[index % 2]:
                st.markdown(f"**{image_path.stem.replace('_', ' ').title()}**")
                st.image(str(image_path), use_container_width=True)
    else:
        st.info("No confusion matrix images found in results/confusion_matrices.")
else:
    st.info("The confusion_matrices folder was not found.")

st.markdown("---")

section_header("ROC Curves", "Compare how well the models distinguish churners from non-churners.")

roc_dir = RESULTS_DIR / "roc_curves"

if roc_dir.exists():
    roc_images = sorted(
        list(roc_dir.glob("*.png")) +
        list(roc_dir.glob("*.jpg"))
    )

    if roc_images:
        for image_path in roc_images:
            st.markdown(f"**{image_path.stem.replace('_', ' ').title()}**")
            st.image(str(image_path), use_container_width=True)
    else:
        st.info("No ROC curve images found in results/roc_curves.")
else:
    st.info("The roc_curves folder was not found.")

# Some evaluation scripts may save plots directly under results/plots
st.markdown("---")

section_header("Additional Evaluation Plots")

plots_dir = RESULTS_DIR / "plots"

if plots_dir.exists():
    other_images = sorted(
        list(plots_dir.glob("*.png")) +
        list(plots_dir.glob("*.jpg"))
    )

    if other_images:
        for image_path in other_images:
            if "shap" not in image_path.name.lower():
                with st.expander(image_path.stem.replace("_", " ").title()):
                    st.image(str(image_path), use_container_width=True)
    else:
        st.info("No additional evaluation plots found.")
