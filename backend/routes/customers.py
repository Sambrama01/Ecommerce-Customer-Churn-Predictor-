
from fastapi import APIRouter, HTTPException, Body
from datetime import datetime, timezone
from backend.database import customers_collection

router = APIRouter(
    prefix="/customers",
    tags=["Customers"]
)


@router.post("/")
def add_customer(customer_data: dict = Body(...)):
    try:
        if not customer_data:
            raise HTTPException(
                status_code=400,
                detail="Customer data cannot be empty"
            )

        customer_data["created_at"] = datetime.now(timezone.utc)

        result = customers_collection.insert_one(customer_data)

        return {
            "status": "success",
            "message": "Customer added successfully!",
            "customer_id": str(result.inserted_id)
        }

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/")
def get_customers():
    try:
        customers = list(customers_collection.find())

        for customer in customers:
            customer["_id"] = str(customer["_id"])
            if "created_at" in customer:
                customer["created_at"] = customer["created_at"].isoformat()

        return {
            "status": "success",
            "total_customers": len(customers),
            "customers": customers
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
