
import time
from google.genai import errors
import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from google import genai
from google.genai import types


ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_PATH)

router = APIRouter(
    prefix="/chatbot",
    tags=["AI Chatbot"]
)

API_KEY = os.getenv("GEMINI_API_KEY")
MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.5-flash-lite"
)

client = genai.Client(api_key=API_KEY) if API_KEY else None

SYSTEM_INSTRUCTION = """
You are ChurnIQ Assistant, the AI assistant for an
E-Commerce Customer Churn Predictor academic project.

Your responsibilities:

1. Answer greetings naturally and politely.
2. Explain the purpose and functionality of this project.
3. Explain customer churn and churn prediction.
4. Explain machine learning algorithms, especially
   Random Forest and other classification algorithms.
5. Explain accuracy, precision, recall, F1-score and ROC-AUC.
6. Explain SHAP values and feature importance.
7. Explain Low Risk, Medium Risk and High Risk predictions.
8. Explain customer retention strategies and recommendations.
9. Help users understand the dashboard pages.

PROJECT INFORMATION:

- Project: E-Commerce Customer Churn Predictor.
- Frontend: Streamlit.
- Backend: FastAPI with Uvicorn.
- Database: MongoDB.
- Machine learning: Multiple classification algorithms.
- Best-performing model in the project: Random Forest.
- Random Forest accuracy: 0.9840.
- Random Forest F1-score: 0.9529.
- Random Forest ROC-AUC: 0.9990.
- High risk threshold: 0.70 or above.
- Medium risk threshold: 0.40 to below 0.70.
- SHAP is used to explain prediction factors.
- The project includes prediction history and
  retention recommendations.

BEHAVIOUR:

- Be friendly, conversational and helpful.
- Keep simple answers short.
- Explain technical concepts in beginner-friendly language.
- Use examples when useful.
- Format answers using Markdown when appropriate.
- Maintain context from previous messages.
- Do not invent project features, datasets or results.
- If you do not know an implementation-specific detail,
  clearly say that it needs to be verified.
- You may answer general questions, but prioritize
  the E-Commerce Customer Churn Predictor project.
"""

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []

@router.get("/health")
@router.post("/chat")
def chat_with_gemini(request: ChatRequest):

    if not client:
        raise HTTPException(
            status_code=500,
            detail="Gemini API key is not configured."
        )

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

    try:
        contents = []

        for item in request.history[-12:]:
            if item.role not in ["user", "model"]:
                continue

            if item.content.strip():
                contents.append({
                    "role": item.role,
                    "parts": [{"text": item.content}]
                })

        contents.append({
            "role": "user",
            "parts": [{"text": request.message}]
        })

        response = None

        for attempt in range(3):
            try:
                response = client.models.generate_content(
                    model=MODEL_NAME,
                    contents=contents,
                    config=types.GenerateContentConfig(
                        system_instruction=SYSTEM_INSTRUCTION,
                        temperature=0.7,
                        max_output_tokens=800
                    )
                )
                break

            except errors.ServerError as e:
                if e.code == 503 and attempt < 2:
                    wait_time = 2 ** (attempt + 1)
                    print(f"Gemini retrying in {wait_time} seconds...")
                    time.sleep(wait_time)
                else:
                    raise

        if response is None:
            raise HTTPException(
                status_code=503,
                detail="Gemini is temporarily unavailable. Please try again."
            )

        answer = response.text

        if not answer:
            raise HTTPException(
                status_code=502,
                detail="Gemini returned an empty response."
            )

        return {
            "status": "success",
            "reply": answer
        }

    except HTTPException:
        raise

    except Exception as e:
        print("GEMINI ERROR:", repr(e))

        raise HTTPException(
            status_code=502,
            detail=f"Gemini error: {str(e)}"
        )
