
import os
from pymongo import MongoClient
from dotenv import load_dotenv

# Load environment variables from project root
load_dotenv()

MONGO_URI = os.getenv("MONGO_URI")
DATABASE_NAME = os.getenv("DATABASE_NAME", "ecommerce_churn_db")

if not MONGO_URI:
    raise ValueError("MONGO_URI is missing from .env file")

# Connect to MongoDB
client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)

# Select database (created automatically when data is inserted)
db = client[DATABASE_NAME]

# Collections (created automatically on first insertion)
customers_collection = db["customers"]
predictions_collection = db["predictions"]


def check_connection():
    try:
        client.admin.command("ping")
        return True
    except Exception as e:
        print("MongoDB connection error:", e)
        return False
