
from fastapi import APIRouter, HTTPException, Body
from datetime import datetime, timezone
from pathlib import Path
import joblib
import pandas as pd

from backend.database import (
    customers_collection,
    predictions_collection
)

from backend.services.recommendation_service import (
    generate_customer_recommendations
)


router = APIRouter(
    prefix="/predictions",
    tags=["Churn Predictions"]
)

ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "best_model.pkl"

if not MODEL_PATH.exists():
    raise FileNotFoundError(
        f"Trained model not found: {MODEL_PATH}"
    )

model = joblib.load(MODEL_PATH)

FEATURE_COLUMNS = list(model.feature_names_in_)

print("Random Forest model loaded for prediction API.")


@router.post("/")
def predict_churn(customer_data: dict = Body(...)):

    try:
        if not customer_data:
            raise HTTPException(
                status_code=400,
                detail="Customer data is empty."
            )

        missing_features = [
            feature
            for feature in FEATURE_COLUMNS
            if feature not in customer_data
        ]

        if missing_features:
            raise HTTPException(
                status_code=400,
                detail={
                    "message": "Missing required customer features.",
                    "missing_features": missing_features
                }
            )

        input_data = pd.DataFrame([
            {
                feature: customer_data[feature]
                for feature in FEATURE_COLUMNS
            }
        ])

        prediction = int(model.predict(input_data)[0])

        probabilities = model.predict_proba(input_data)[0]
        class_labels = list(model.classes_)
        churn_index = class_labels.index(1)

        churn_probability = float(
            probabilities[churn_index]
        )

        churn_percentage = round(
            churn_probability * 100,
            2
        )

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

        # Generate individual explanations and actions.
        # Low-risk customers receive empty lists.
        contributing_factors, recommendations = (
            generate_customer_recommendations(
                model=model,
                customer_data=customer_data,
                risk_level=risk_level
            )
        )

        current_time = datetime.now(timezone.utc)

        # Save customer information.
        customer_document = dict(customer_data)
        customer_document["created_at"] = current_time

        customer_result = customers_collection.insert_one(
            customer_document
        )

        customer_mongo_id = str(
            customer_result.inserted_id
        )

        # Save prediction, SHAP factors, and recommendations.
        prediction_document = {
            "customer_mongo_id": customer_mongo_id,
            "CustomerID": customer_data.get("CustomerID"),
            "predicted_churn": prediction,
            "churn_status": churn_status,
            "churn_probability": churn_probability,
            "churn_percentage": churn_percentage,
            "risk_level": risk_level,
            "model_used": "Random Forest",
            "contributing_factors": contributing_factors,
            "recommendations": recommendations,
            "created_at": current_time
        }

        prediction_result = predictions_collection.insert_one(
            prediction_document
        )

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
            "risk_level": risk_level,
            "contributing_factors": contributing_factors,
            "recommendations": recommendations
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(e)}"
        )


@router.get("/")
def get_predictions():

    try:
        predictions = list(
            predictions_collection.find().sort(
                "created_at",
                -1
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
