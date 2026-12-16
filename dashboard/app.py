
import streamlit as st

from components import apply_theme

st.set_page_config(
    page_title="ChurnIQ | E-Commerce Analytics",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_theme()

overview = st.Page(
    "pages/Overview.py",
    title="Overview",
    icon="🏠",
    default=True
)

customer_analytics = st.Page(
    "pages/Customer_Analytics.py",
    title="Customer Analytics",
    icon="👥"
)

churn_analysis = st.Page(
    "pages/Churn_Analysis.py",
    title="Churn Analysis",
    icon="📉"
)

model_comparison = st.Page(
    "pages/Model_Comparison.py",
    title="Model Comparison",
    icon="⚖️"
)

model_evaluation = st.Page(
    "pages/Model_Evaluation.py",
    title="Model Evaluation",
    icon="🎯"
)

churn_prediction = st.Page(
    "pages/Churn_Prediction.py",
    title="Churn Prediction",
    icon="🤖"
)

ai_insights = st.Page(
    "pages/AI_Insights.py",
    title="AI Insights",
    icon="🧠"
)

retention = st.Page(
    "pages/Retention_Recommendations.py",
    title="Retention Recommendations",
    icon="💡"
)

history = st.Page(
    "pages/Prediction_History.py",
    title="Prediction History",
    icon="📋"
)
ai_chatbot = st.Page(
    "pages/AI_Chatbot.py",
    title="AI Chatbot",
    icon="💬"
)
navigation = st.navigation({
    "DASHBOARD": [
        overview,
        customer_analytics,
        churn_analysis
    ],
    "MACHINE LEARNING": [
        model_comparison,
        model_evaluation,
        churn_prediction,
        ai_insights
    ],
    "CUSTOMER SUCCESS": [
        retention,
        history
    ]
})
navigation = st.navigation({
    "DASHBOARD": [
        overview,
        customer_analytics,
        churn_analysis
    ],
    "MACHINE LEARNING": [
        model_comparison,
        model_evaluation,
        churn_prediction,
        ai_insights
    ],
    "CUSTOMER SUCCESS": [
        retention,
        history
    ],
    "AI ASSISTANT": [
        ai_chatbot
    ]
})

navigation.run()
