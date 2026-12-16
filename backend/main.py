from backend.routes.chatbot import router as chatbot_router
from fastapi import FastAPI

from backend.database import check_connection

from backend.routes.customers import (
    router as customers_router
)

from backend.routes.predictions import (
    router as predictions_router
)


app = FastAPI(
    title="E-Commerce Customer Churn Predictor API",
    description="Backend API for customer management and AI-based churn prediction",
    version="1.0.0"
)


@app.get("/")
def home():
    return {
        "message": "E-Commerce Customer Churn Predictor API is running!"
    }


@app.get("/health")
def health_check():

    if check_connection():
        return {
            "status": "success",
            "message": "MongoDB connected successfully!"
        }

    return {
        "status": "error",
        "message": "MongoDB connection failed!"
    }


# Register API routes
app.include_router(customers_router)
app.include_router(predictions_router)
app.include_router(chatbot_router)
