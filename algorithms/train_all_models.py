
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from xgboost import XGBClassifier


# ==========================================
# 1. PROJECT PATHS
# ==========================================

ROOT_DIR = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT_DIR / "data"
MODEL_DIR = ROOT_DIR / "models"
RESULT_DIR = ROOT_DIR / "results"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULT_DIR.mkdir(parents=True, exist_ok=True)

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
    raise FileNotFoundError(
        "Dataset not found. Place your cleaned CSV inside the data folder."
    )

print("\nDataset:", DATA_FILE.name)


# ==========================================
# 2. LOAD DATA
# ==========================================

df = pd.read_csv(DATA_FILE)

print("\nDataset shape:", df.shape)

if "Churn" not in df.columns:
    raise ValueError("The dataset must contain a Churn column.")

df = df.dropna(subset=["Churn"]).copy()

if not pd.api.types.is_numeric_dtype(df["Churn"]):
    target_mapping = {
        "yes": 1,
        "no": 0,
        "1": 1,
        "0": 0,
        "true": 1,
        "false": 0
    }

    y = df["Churn"].astype(str).str.strip().str.lower().map(
        target_mapping
    )
else:
    y = pd.to_numeric(df["Churn"], errors="coerce")

if y.isna().any() or not set(y.unique()).issubset({0, 1}):
    raise ValueError("Churn must contain only 0 and 1 values.")

y = y.astype(int)

drop_columns = ["Churn"]

if "CustomerID" in df.columns:
    drop_columns.append("CustomerID")

X = df.drop(columns=drop_columns)

print("\nChurn distribution:")
print(y.value_counts())

print("\nChurn percentage:")
print((y.value_counts(normalize=True) * 100).round(2))


# ==========================================
# 3. TRAIN-TEST SPLIT
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining records:", len(X_train))
print("Testing records:", len(X_test))


# ==========================================
# 4. PREPROCESSING
# ==========================================

numeric_columns = X_train.select_dtypes(
    include=["int64", "int32", "float64", "float32"]
).columns.tolist()

categorical_columns = [
    column for column in X_train.columns
    if column not in numeric_columns
]


def create_preprocessor():

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    return ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])


# ==========================================
# 5. DEFINE AI ALGORITHMS
# ==========================================

negative_count = int((y_train == 0).sum())
positive_count = int((y_train == 1).sum())

if positive_count == 0:
    raise ValueError("No churn-positive records in training data.")

models = {

    "Logistic Regression": LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    ),

    "XGBoost": XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.9,
        colsample_bytree=0.9,
        scale_pos_weight=negative_count / positive_count,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1
    )
}


# ==========================================
# 6. TRAIN AND EVALUATE
# ==========================================

results = []
trained_models = {}

for model_name, classifier in models.items():

    print("\n" + "=" * 55)
    print("Training:", model_name)
    print("=" * 55)

    pipeline = Pipeline([
        ("preprocessor", create_preprocessor()),
        ("classifier", classifier)
    ])

    pipeline.fit(X_train, y_train)

    predictions = pipeline.predict(X_test)
    probabilities = pipeline.predict_proba(X_test)[:, 1]

    metrics = {
        "Model": model_name,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities)
    }

    results.append(metrics)
    trained_models[model_name] = pipeline

    safe_name = model_name.lower().replace(" ", "_")

    joblib.dump(
        pipeline,
        MODEL_DIR / f"{safe_name}.pkl"
    )

    np.save(
        RESULT_DIR / f"{safe_name}_confusion_matrix.npy",
        confusion_matrix(y_test, predictions)
    )

    print("\nMetrics:")
    print(pd.Series(metrics))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["No Churn", "Churn"],
        zero_division=0
    ))

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))


# ==========================================
# 7. MODEL COMPARISON
# ==========================================

results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    by="ROC-AUC",
    ascending=False
).reset_index(drop=True)

results_df.to_csv(
    RESULT_DIR / "model_comparison.csv",
    index=False
)

best_model_name = results_df.iloc[0]["Model"]

best_model = trained_models[best_model_name]

joblib.dump(
    best_model,
    MODEL_DIR / "best_model.pkl"
)

print("\n" + "=" * 55)
print("FINAL MODEL COMPARISON")
print("=" * 55)

print(results_df.to_string(index=False))

print("\nBest model based on ROC-AUC:", best_model_name)

print("\nAll three models trained successfully!")
print("Models saved in:", MODEL_DIR)
print("Results saved in:", RESULT_DIR)
