
import os
import joblib
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import shap

from sklearn.model_selection import train_test_split

# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_PATH = os.path.join(ROOT_DIR, "models", "best_model.pkl")
RESULTS_DIR = os.path.join(ROOT_DIR, "results", "plots")

os.makedirs(RESULTS_DIR, exist_ok=True)

# --------------------------------------------------
# 2. LOAD DATASET
# --------------------------------------------------

print("\nStarting SHAP explainability analysis...")

possible_files = [
    "cleaned_churn_data.csv",
    "cleaned_ecommerce_data.csv",
    "ecommerce_churn.csv"
]

DATA_PATH = None

for filename in possible_files:
    candidate = os.path.join(ROOT_DIR, "data", filename)
    if os.path.exists(candidate):
        DATA_PATH = candidate
        break

if DATA_PATH is None:
    raise FileNotFoundError(
        "Dataset not found inside the data folder."
    )

df = pd.read_csv(DATA_PATH)

if "Churn" not in df.columns:
    raise ValueError("The dataset must contain a Churn column.")

df = df.dropna(subset=["Churn"]).copy()

# Convert target into binary values
if df["Churn"].dtype == "object":
    churn_mapping = {
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
        "true": 1,
        "false": 0
    }

    df["Churn"] = (
        df["Churn"]
        .astype(str)
        .str.strip()
        .str.lower()
        .map(churn_mapping)
    )

if df["Churn"].isna().any():
    raise ValueError("Churn contains unsupported target values.")

X = df.drop(columns=["Churn", "CustomerID"], errors="ignore")
y = df["Churn"].astype(int)

# Recreate the same test split used during training
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# --------------------------------------------------
# 3. LOAD BEST MODEL
# --------------------------------------------------

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Best model not found. Run train_all_models.py first."
    )

model = joblib.load(MODEL_PATH)

print("Best model loaded successfully.")

# --------------------------------------------------
# 4. TRANSFORM TEST DATA
# --------------------------------------------------

preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["classifier"]

X_transformed = preprocessor.transform(X_test)

if hasattr(X_transformed, "toarray"):
    X_transformed = X_transformed.toarray()

feature_names = preprocessor.get_feature_names_out()

X_transformed_df = pd.DataFrame(
    X_transformed,
    columns=feature_names,
    index=X_test.index
)

# Use a manageable sample for SHAP
sample_size = min(500, len(X_transformed_df))

X_sample = X_transformed_df.sample(
    n=sample_size,
    random_state=42
)

print(f"Analysing {sample_size} customer records...")

# --------------------------------------------------
# 5. CALCULATE SHAP VALUES
# --------------------------------------------------

print("Calculating SHAP values...")

if hasattr(classifier, "feature_importances_"):
    explainer = shap.TreeExplainer(classifier)
    raw_shap_values = explainer.shap_values(X_sample)

    expected_value = explainer.expected_value

    if isinstance(raw_shap_values, list):
        shap_values = raw_shap_values[1]
    elif isinstance(raw_shap_values, shap.Explanation):
        shap_values = raw_shap_values.values
    else:
        shap_values = np.asarray(raw_shap_values)

    # Select the positive class for binary classification
    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    if np.ndim(expected_value) > 0:
        base_value = np.asarray(expected_value).flatten()[1]
    else:
        base_value = float(expected_value)

elif hasattr(classifier, "coef_"):
    background = X_transformed_df.sample(
        n=min(100, len(X_transformed_df)),
        random_state=42
    )

    explainer = shap.LinearExplainer(classifier, background)
    explanation = explainer(X_sample)

    shap_values = explanation.values
    expected_value = explainer.expected_value

    if shap_values.ndim == 3:
        shap_values = shap_values[:, :, 1]

    if np.ndim(expected_value) > 0:
        base_value = np.asarray(expected_value).flatten()[1]
    else:
        base_value = float(expected_value)

else:
    raise ValueError(
        "The selected model is not supported by this SHAP script."
    )

print("SHAP values calculated successfully.")

# --------------------------------------------------
# 6. GLOBAL SHAP SUMMARY PLOT
# --------------------------------------------------

plt.figure()

shap.summary_plot(
    shap_values,
    X_sample,
    show=False,
    max_display=15
)

plt.title("SHAP Summary - Customer Churn")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "shap_summary.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 7. SHAP FEATURE IMPORTANCE
# --------------------------------------------------

mean_importance = np.abs(shap_values).mean(axis=0)

importance_df = pd.DataFrame({
    "Feature": feature_names,
    "Mean_SHAP_Importance": mean_importance
}).sort_values(
    by="Mean_SHAP_Importance",
    ascending=False
)

importance_df.to_csv(
    os.path.join(ROOT_DIR, "results", "shap_feature_importance.csv"),
    index=False
)

top_features = importance_df.head(15).sort_values(
    by="Mean_SHAP_Importance"
)

plt.figure(figsize=(10, 7))

plt.barh(
    top_features["Feature"],
    top_features["Mean_SHAP_Importance"]
)

plt.xlabel("Mean Absolute SHAP Value")
plt.ylabel("Features")
plt.title("Top Features Influencing Customer Churn")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "shap_feature_importance.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 8. INDIVIDUAL CUSTOMER EXPLANATION
# --------------------------------------------------

customer_index = 0

customer_explanation = shap.Explanation(
    values=shap_values[customer_index],
    base_values=base_value,
    data=X_sample.iloc[customer_index].values,
    feature_names=feature_names
)

plt.figure()

shap.plots.waterfall(
    customer_explanation,
    max_display=15,
    show=False
)

plt.title("Individual Customer Churn Explanation")
plt.tight_layout()

plt.savefig(
    os.path.join(RESULTS_DIR, "shap_customer_explanation.png"),
    dpi=300,
    bbox_inches="tight"
)

plt.close()

# --------------------------------------------------
# 9. DISPLAY TOP FEATURES
# --------------------------------------------------

print("\n" + "=" * 55)
print("TOP FEATURES INFLUENCING CUSTOMER CHURN")
print("=" * 55)

print(importance_df.head(10).to_string(index=False))

print("\nSHAP EXPLAINABILITY COMPLETED SUCCESSFULLY!")

print("\nGenerated files:")
print("1. results/plots/shap_summary.png")
print("2. results/plots/shap_feature_importance.png")
print("3. results/plots/shap_customer_explanation.png")
print("4. results/shap_feature_importance.csv")
