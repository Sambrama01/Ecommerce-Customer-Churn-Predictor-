
import streamlit as st
import requests

st.set_page_config(
    page_title="ChurnIQ | AI Chatbot",
    page_icon="💬",
    layout="wide"
)

# Match the existing dashboard theme
from components import apply_theme
apply_theme()

API_URL = "http://127.0.0.1:8000/chatbot/chat"

st.title("💬 AI Chatbot")
st.caption(
    "Your intelligent assistant for the "
    "E-Commerce Customer Churn Predictor."
)

st.markdown("---")

# Initialize conversation history
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

# Header and clear button
col1, col2 = st.columns([5, 1])

with col1:
    st.markdown("### 🤖 ChurnIQ Assistant")
    st.caption("Ask me anything about customer churn and this project.")

with col2:
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.chat_messages = []
        st.rerun()

st.markdown("---")

# Welcome message
if not st.session_state.chat_messages:
    with st.chat_message("assistant", avatar="🤖"):
        st.markdown(
            """
            Hey there! 👋

            I'm **ChurnIQ Assistant**, your AI-powered project assistant.

            I can help you with:

            - Understanding customer churn
            - Machine learning algorithms
            - Model performance and evaluation metrics
            - SHAP explanations
            - Churn risk predictions
            - Customer retention recommendations

            What would you like to know today?
            """
        )

# Display previous messages
for message in st.session_state.chat_messages:

    with st.chat_message(
        message["role"],
        avatar="🤖" if message["role"] == "assistant" else "👤"
    ):
        st.markdown(message["content"])

# Chat input
user_input = st.chat_input("Ask ChurnIQ Assistant anything...")

if user_input:

    # Display and save user message
    st.session_state.chat_messages.append({
        "role": "user",
        "content": user_input
    })

    with st.chat_message("user", avatar="👤"):
        st.markdown(user_input)

    # Prepare previous conversation for Gemini
    history = []

    for message in st.session_state.chat_messages[:-1]:
        history.append({
            "role": (
                "model"
                if message["role"] == "assistant"
                else "user"
            ),
            "content": message["content"]
        })

    # Get Gemini response
    with st.chat_message("assistant", avatar="🤖"):

        with st.spinner("ChurnIQ is thinking..."):

            try:
                response = requests.post(
                    API_URL,
                    json={
                        "message": user_input,
                        "history": history
                    },
                    timeout=60
                )

                if response.status_code == 200:

                    answer = response.json()["reply"]

                    st.markdown(answer)

                    st.session_state.chat_messages.append({
                        "role": "assistant",
                        "content": answer
                    })

                else:
                    try:
                        error = response.json().get(
                            "detail",
                            "Something went wrong."
                        )
                    except ValueError:
                        error = "Unexpected backend response."

                    st.error(f"Chatbot error: {error}")

            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to FastAPI. "
                    "Please make sure your backend is running."
                )

            except requests.exceptions.Timeout:
                st.error(
                    "Gemini took too long to respond. "
                    "Please try again."
                )

            except Exception as e:
                st.error(f"Unexpected error: {e}")