import os
from pathlib import Path

from dotenv import load_dotenv
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# --------------------------------------------------
# ENVIRONMENT CONFIGURATION
# --------------------------------------------------

ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
load_dotenv(ENV_PATH)

router = APIRouter(
    prefix="/chatbot",
    tags=["AI Chatbot"]
)

API_KEY = os.getenv("GEMINI_API_KEY")

MODEL_NAME = os.getenv(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

client = (
    genai.Client(
        api_key=API_KEY,
        http_options=types.HttpOptions(
            timeout=10000,
            retry_options=types.HttpRetryOptions(
                attempts=1
            )
        )
    )
    if API_KEY else None
)

# --------------------------------------------------
# PROJECT KNOWLEDGE BASE
# --------------------------------------------------

KNOWLEDGE = [
    {
        "question": "What is customer churn?",
        "keywords": "customer leaving stopping purchases losing customers",
        "answer": """
Customer churn refers to customers who stop purchasing products or
using a company's services.

Churn prediction uses machine learning to identify customers who
are likely to leave, allowing businesses to take preventive action.
"""
    },
    {
        "question": "What is SHAP?",
        "keywords": "SHAP explainable AI feature contribution shapley values",
        "answer": """
SHAP stands for SHapley Additive exPlanations.

It is an Explainable AI technique used to understand how individual
features contribute to a machine learning prediction.

In our project, SHAP helps explain why a customer receives a
particular churn prediction by showing which features increase
or decrease the predicted churn probability.
"""
    },
    {
        "question": "Why is SHAP used in this project?",
        "keywords": "purpose importance need shap model explanation",
        "answer": """
SHAP is used to make our churn prediction model more interpretable.

Instead of only showing whether a customer is likely to churn,
it helps us understand which customer attributes influenced
that prediction.

This makes the model's decisions easier to understand.
"""
    },
    {
        "question": "What is Random Forest?",
        "keywords": "random forest ensemble decision trees classification algorithm",
        "answer": """
Random Forest is an ensemble machine learning algorithm that
combines predictions from multiple decision trees.

For classification, the trees collectively determine the
predicted class.

Our project selected Random Forest as the best-performing model
based on its evaluation results.
"""
    },
    {
        "question": "Why was Random Forest selected?",
        "keywords": "best model selection model performance comparison",
        "answer": """
Random Forest was selected because it achieved the strongest
overall performance among the evaluated models in our project.

Its recorded evaluation results are:

- Accuracy: 98.40%
- F1-score: 95.29%
- ROC-AUC: 0.9990

These results supported its selection as our final model.
"""
    },
    {
        "question": "What is accuracy?",
        "keywords": "correct predictions total predictions accuracy metric",
        "answer": """
Accuracy measures the proportion of all predictions that
the model classified correctly.

Formula:

Accuracy = Correct Predictions / Total Predictions

It provides an overall measure of model correctness.
"""
    },
    {
        "question": "What is precision?",
        "keywords": "precision true positives false positives",
        "answer": """
Precision measures how many customers predicted as churners
were actually churners.

High precision means the model makes fewer false positive
churn predictions.
"""
    },
    {
        "question": "What is recall?",
        "keywords": "recall sensitivity true positives false negatives",
        "answer": """
Recall measures how many actual churners were correctly
identified by the model.

High recall means the model misses fewer customers
who are genuinely likely to churn.
"""
    },
    {
        "question": "What is F1-score?",
        "keywords": "f1 score precision recall harmonic mean",
        "answer": """
F1-score is the harmonic mean of precision and recall.

It balances both metrics and is useful when evaluating
classification models, especially when class distributions
are imbalanced.
"""
    },
    {
        "question": "What is ROC-AUC?",
        "keywords": "receiver operating characteristic area under curve",
        "answer": """
ROC-AUC stands for Area Under the Receiver Operating
Characteristic Curve.

It measures how well a classification model distinguishes
between the two classes across different classification thresholds.

A value closer to 1 indicates stronger discrimination.
"""
    },
    {
        "question": "What is a confusion matrix?",
        "keywords": "true positive true negative false positive false negative",
        "answer": """
A confusion matrix evaluates a classification model using
four outcomes:

- True Positive: Correctly predicted churn.
- True Negative: Correctly predicted non-churn.
- False Positive: Predicted churn when the customer did not churn.
- False Negative: Failed to identify an actual churner.

It helps us understand the types of prediction errors.
"""
    },
    {
        "question": "What are the churn risk categories?",
        "keywords": "high medium low risk thresholds probability",
        "answer": """
Our project uses the following churn risk categories:

- High Risk: Probability of 0.70 or above.
- Medium Risk: Probability from 0.40 to below 0.70.
- Low Risk: Probability below 0.40.

These categories help prioritize customers who may need
retention attention.
"""
    },
    {
        "question": "What are retention recommendations?",
        "keywords": "customer retention strategies offers discounts prevent churn",
        "answer": """
Retention recommendations are strategies designed to reduce
the possibility of customers leaving.

Examples include personalized offers, loyalty rewards,
targeted discounts and improved customer engagement.

Our project provides recommendations based on customer
churn risk and relevant prediction factors.
"""
    },
    {
        "question": "What is MongoDB used for?",
        "keywords": "database storage prediction history mongodb",
        "answer": """
MongoDB is the database used in our project.

It stores application data, including prediction-related
records and prediction history.

It provides flexible document-based storage.
"""
    },
    {
        "question": "What is FastAPI?",
        "keywords": "backend API Python server endpoints",
        "answer": """
FastAPI is a Python web framework used to develop the
backend APIs of our application.

It connects the Streamlit frontend with backend functionality,
including machine learning predictions and chatbot requests.
"""
    },
    {
        "question": "What is Streamlit?",
        "keywords": "frontend dashboard web application Python",
        "answer": """
Streamlit is a Python framework used to build the frontend
of our E-Commerce Customer Churn Predictor.

It provides the dashboard, prediction interface,
visualizations, chatbot and other application pages.
"""
    },
    {
        "question": "What is the purpose of this project?",
        "keywords": "project objective aim purpose ecommerce churn predictor",
        "answer": """
The purpose of our project is to predict customers who are
likely to stop purchasing from an e-commerce business.

It uses machine learning to identify churn risk, explain
important prediction factors and provide retention
recommendations to help businesses improve customer loyalty.
"""
    },
    {
        "question": "What is machine learning?",
        "keywords": "ML artificial intelligence training data patterns prediction",
        "answer": """
Machine learning is a branch of artificial intelligence
that enables computers to learn patterns from data and
make predictions without explicitly programming every rule.

Our project uses supervised machine learning classification
algorithms to predict customer churn.
"""
    },
    {
        "question": "What is feature importance?",
        "keywords": "important variables attributes influence prediction",
        "answer": """
Feature importance indicates which input variables contribute
most to a machine learning model's predictions.

It helps identify customer characteristics that are useful
for predicting churn.

SHAP provides a more detailed explanation of feature
contributions for individual predictions.
"""
    },
    {
        "question": "What is prediction history?",
        "keywords": "previous predictions saved records history",
        "answer": """
Prediction History allows users to review previously
generated churn predictions.

It helps maintain a record of prediction activity and
allows users to revisit earlier results.
"""
    },
]


# --------------------------------------------------
# BUILD TF-IDF SEARCH ENGINE
# --------------------------------------------------

DOCUMENTS = [
    (
        item["question"] + " " +
        item["keywords"] + " " +
        item["answer"]
    )
    for item in KNOWLEDGE
]

vectorizer = TfidfVectorizer(
    lowercase=True,
    ngram_range=(1, 2),
    stop_words="english"
)

knowledge_matrix = vectorizer.fit_transform(DOCUMENTS)


def get_offline_answer(question: str) -> str:

    cleaned = question.lower().strip()

    # Handle greetings
    greetings = [
        "hi", "hello", "hey", "hii",
        "good morning", "good afternoon",
        "good evening"
    ]

    if cleaned in greetings:
        return (
            "Hello! 👋 I'm ChurnIQ Assistant. "
            "I can help you understand customer churn, "
            "machine learning models, SHAP explanations, "
            "evaluation metrics and retention strategies. "
            "What would you like to know?"
        )

    query_vector = vectorizer.transform([question])

    similarities = cosine_similarity(
        query_vector,
        knowledge_matrix
    ).flatten()

    best_index = similarities.argmax()
    best_score = similarities[best_index]

    if best_score >= 0.12:
        return KNOWLEDGE[best_index]["answer"].strip()

    return (
        "I'm here to help with the E-Commerce Customer "
        "Churn Predictor. You can ask me about customer "
        "churn, Random Forest, SHAP, model evaluation, "
        "prediction results or retention recommendations."
    )


# --------------------------------------------------
# GEMINI SYSTEM INSTRUCTION
# --------------------------------------------------

SYSTEM_INSTRUCTION = """
You are ChurnIQ Assistant, the AI assistant for an
E-Commerce Customer Churn Predictor academic project.

Answer greetings naturally and politely.

Explain customer churn, machine learning algorithms,
Random Forest, evaluation metrics, SHAP, churn risk
categories, retention strategies and dashboard features.

PROJECT INFORMATION:

- Frontend: Streamlit.
- Backend: FastAPI with Uvicorn.
- Database: MongoDB.
- Best-performing model: Random Forest.
- Accuracy: 0.9840.
- F1-score: 0.9529.
- ROC-AUC: 0.9990.
- High risk: 0.70 or above.
- Medium risk: 0.40 to below 0.70.
- Low risk: below 0.40.
- SHAP explains prediction factors.
- The project includes prediction history
  and retention recommendations.

Be friendly and conversational.
Keep simple answers short.
Explain technical concepts in beginner-friendly language.
Do not invent implementation-specific details.
Use Markdown when appropriate.
"""


# --------------------------------------------------
# REQUEST MODELS
# --------------------------------------------------

class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = Field(default_factory=list)


# --------------------------------------------------
# MAIN CHATBOT ENDPOINT
# --------------------------------------------------

@router.post("/chat")
def chat_with_gemini(request: ChatRequest):

    if not request.message.strip():
        raise HTTPException(
            status_code=400,
            detail="Message cannot be empty."
        )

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

    # STEP 1: TRY GEMINI FIRST

    if client:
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

            answer = response.text

            if answer and answer.strip():
                print("CHATBOT SOURCE: GEMINI")

                return {
                    "status": "success",
                    "reply": answer.strip()
                }

        except Exception as e:
            print("GEMINI FAILED:", repr(e))

    # STEP 2: AUTOMATIC OFFLINE FALLBACK

    try:
        offline_answer = get_offline_answer(request.message)

        print("CHATBOT SOURCE: OFFLINE KNOWLEDGE BASE")

        return {
            "status": "success",
            "reply": offline_answer
        }

    except Exception as e:
        print("OFFLINE CHATBOT ERROR:", repr(e))

        return {
            "status": "success",
            "reply": "Sorry, I couldn't process that question. Please try asking about customer churn, SHAP or machine learning."
        }