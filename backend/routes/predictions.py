
from fastapi import APIRouter, HTTPException, Body
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from backend.database import (
    customers_collection,
    predictions_collection
)

router = APIRouter(
    prefix="/predictions",
    tags=["Churn Predictions"]
)

# --------------------------------------------------
# LOAD TRAINED MODEL
# --------------------------------------------------

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "best_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}. "
        "Run algorithms/train_all_models.py first."
    )

model = joblib.load(MODEL_PATH)

# Get the exact feature columns used during training
FEATURE_COLUMNS = list(model.feature_names_in_)

print("Random Forest model loaded for prediction API.")


# --------------------------------------------------
# PREDICT CUSTOMER CHURN
# --------------------------------------------------

@router.post("/")
def predict_churn(customer_data: dict = Body(...)):

    try:
        if not customer_data:
            raise HTTPException(
                status_code=400,
                detail="Customer details cannot be empty."
            )

        # Check that all model input features are provided
        missing_features = [
            feature
            for feature in FEATURE_COLUMNS
            if feature not in customer_data
            or customer_data[feature] is None
        ]

        if missing_features:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Some required customer details are missing.",
                    "missing_features": missing_features
                }
            )

        # Prepare input in the exact training column order
        input_data = pd.DataFrame(
            [{
                feature: customer_data[feature]
                for feature in FEATURE_COLUMNS
            }]
        )

        # Generate prediction
        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]

        # Find the probability corresponding to churn = 1
        class_labels = list(model.classes_)
        churn_index = class_labels.index(1)

        churn_probability = float(
            probabilities[churn_index]
        )

        churn_percentage = round(
            churn_probability * 100, 2
        )

        # Determine risk category
        if churn_probability >= 0.70:
            risk_level = "High"
        elif churn_probability >= 0.40:
            risk_level = "Medium"
        else:
            risk_level = "Low"

        churn_status = (
            "Likely to Churn"
            if prediction == 1
            else "Not Likely to Churn"
        )

        current_time = datetime.now(timezone.utc)

        # --------------------------------------------------
        # SAVE CUSTOMER IN MONGODB
        # --------------------------------------------------

        customer_document = dict(customer_data)
        customer_document["created_at"] = current_time

        customer_result = customers_collection.insert_one(
            customer_document
        )

        customer_mongo_id = str(customer_result.inserted_id)

        # --------------------------------------------------
        # SAVE PREDICTION IN MONGODB
        # --------------------------------------------------

        prediction_document = {
            "customer_mongo_id": customer_mongo_id,
            "CustomerID": customer_data.get("CustomerID"),
            "predicted_churn": prediction,
            "churn_status": churn_status,
            "churn_probability": churn_probability,
            "churn_percentage": churn_percentage,
            "risk_level": risk_level,
            "model_used": "Random Forest",
            "created_at": current_time
        }

        prediction_result = predictions_collection.insert_one(
            prediction_document
        )

        # --------------------------------------------------
        # RETURN RESULT
        # --------------------------------------------------

        return {
            "status": "success",
            "message": "Customer churn prediction completed successfully!",
            "customer_mongo_id": customer_mongo_id,
            "prediction_id": str(prediction_result.inserted_id),
            "model_used": "Random Forest",
            "predicted_churn": prediction,
            "churn_status": churn_status,
            "churn_probability": churn_probability,
            "churn_percentage": churn_percentage,
            "risk_level": risk_level
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


# --------------------------------------------------
# GET ALL SAVED PREDICTIONS
# --------------------------------------------------

@router.get("/")
def get_predictions():

    try:
        predictions = list(
            predictions_collection.find().sort(
                "created_at", -1
            )
        )

        for item in predictions:
            item["_id"] = str(item["_id"])

            if "created_at" in item:
                item["created_at"] = (
                    item["created_at"].isoformat()
                )

        return {
            "status": "success",
            "total_predictions": len(predictions),
            "predictions": predictions
        }

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
