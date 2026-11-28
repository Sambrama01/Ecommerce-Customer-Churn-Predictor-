
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    classification_report
)


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results"

CONFUSION_DIR = RESULT_DIR / "confusion_matrices"
ROC_DIR = RESULT_DIR / "roc_curves"
PLOT_DIR = RESULT_DIR / "plots"

for folder in [CONFUSION_DIR, ROC_DIR, PLOT_DIR]:
    folder.mkdir(parents=True, exist_ok=True)


# ==========================================
# 2. LOAD DATASET
# ==========================================

possible_files = [
    DATA_DIR / "cleaned_churn_data.csv",
    DATA_DIR / "cleaned_ecommerce_data.csv",
    DATA_DIR / "ecommerce_churn.csv"
]

DATA_FILE = next(
    (file for file in possible_files if file.exists()),
    None
)

if DATA_FILE is None:
    raise FileNotFoundError("Cleaned dataset not found.")

df = pd.read_csv(DATA_FILE)
df = df.dropna(subset=["Churn"]).copy()

if not pd.api.types.is_numeric_dtype(df["Churn"]):
    mapping = {
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
        "true": 1,
        "false": 0
    }

    y = df["Churn"].astype(str).str.strip().str.lower().map(mapping)
else:
    y = pd.to_numeric(df["Churn"], errors="coerce")

if y.isna().any() or not set(y.unique()).issubset({0, 1}):
    raise ValueError("Invalid Churn target values.")

y = y.astype(int)

drop_columns = ["Churn"]

if "CustomerID" in df.columns:
    drop_columns.append("CustomerID")

X = df.drop(columns=drop_columns)


# ==========================================
# 3. RECREATE THE SAME TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)


# ==========================================
# 4. LOAD TRAINED MODELS
# ==========================================

model_files = {
    "Logistic Regression": "logistic_regression.pkl",
    "Random Forest": "random_forest.pkl",
    "XGBoost": "xgboost.pkl"
}

evaluation_results = []
roc_data = {}

print("\nStarting model evaluation...")


# ==========================================
# 5. EVALUATE EACH MODEL
# ==========================================

for model_name, filename in model_files.items():

    model_path = MODEL_DIR / filename

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model not found: {model_path}. Train the models first."
        )

    model = joblib.load(model_path)

    predictions = model.predict(X_test)
    probabilities = model.predict_proba(X_test)[:, 1]

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )
    auc = roc_auc_score(y_test, probabilities)

    evaluation_results.append({
        "Model": model_name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "ROC-AUC": auc
    })

    # --------------------------------------
    # CONFUSION MATRIX
    # --------------------------------------

    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["No Churn", "Churn"],
        yticklabels=["No Churn", "Churn"]
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    safe_name = model_name.lower().replace(" ", "_")

    plt.savefig(
        CONFUSION_DIR / f"{safe_name}.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------
    # ROC CURVE
    # --------------------------------------

    fpr, tpr, thresholds = roc_curve(
        y_test,
        probabilities
    )

    roc_data[model_name] = (fpr, tpr, auc)

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"AUC = {auc:.3f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random Classifier"
    )

    plt.title(f"{model_name} - ROC Curve")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        ROC_DIR / f"{safe_name}_roc.png",
        dpi=300
    )

    plt.close()

    # --------------------------------------
    # CLASSIFICATION REPORT
    # --------------------------------------

    report = classification_report(
        y_test,
        predictions,
        target_names=["No Churn", "Churn"],
        output_dict=True,
        zero_division=0
    )

    pd.DataFrame(report).transpose().to_csv(
        RESULT_DIR / f"{safe_name}_classification_report.csv"
    )

    print(f"\n{model_name} evaluated successfully.")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")
    print(f"ROC-AUC: {auc:.4f}")


# ==========================================
# 6. COMBINED ROC CURVE
# ==========================================

plt.figure(figsize=(9, 6))

for model_name, (fpr, tpr, auc) in roc_data.items():

    plt.plot(
        fpr,
        tpr,
        label=f"{model_name} (AUC = {auc:.3f})"
    )

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.title("ROC Curve Comparison")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    ROC_DIR / "combined_roc_curve.png",
    dpi=300
)

plt.close()


# ==========================================
# 7. MODEL COMPARISON GRAPH
# ==========================================

results_df = pd.DataFrame(evaluation_results)

results_df = results_df.sort_values(
    by="ROC-AUC",
    ascending=False
)

results_df.to_csv(
    RESULT_DIR / "evaluation_metrics.csv",
    index=False
)

comparison = results_df.set_index("Model")[
    ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]
]

comparison.plot(
    kind="bar",
    figsize=(12, 6)
)

plt.title("Performance Comparison of Churn Prediction Models")
plt.ylabel("Score")
plt.xlabel("Algorithm")
plt.ylim(0, 1.05)
plt.xticks(rotation=0)
plt.legend(loc="lower right")
plt.tight_layout()

plt.savefig(
    PLOT_DIR / "model_comparison.png",
    dpi=300
)

plt.close()


# ==========================================
# 8. FINAL RESULTS
# ==========================================

print("\n" + "=" * 60)
print("FINAL MODEL EVALUATION")
print("=" * 60)

print(results_df.to_string(index=False))

print("\nBest model based on ROC-AUC:")
print(results_df.iloc[0]["Model"])

print("\nAll evaluation graphs and reports saved successfully!")
print("Results location:", RESULT_DIR)
