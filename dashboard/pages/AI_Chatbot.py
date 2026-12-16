import streamlit as st
import requests

st.set_page_config(
    page_title="ChurnIQ | AI Chatbot",
    page_icon="💬",
    layout="wide"
)

# Match the existing dashboard theme
from components import apply_theme, API_URL
apply_theme()

st.markdown(
    """
    <style>
    .churniq-welcome {
        position: relative;
        overflow: hidden;
        margin: 0.5rem auto 1.5rem;
        padding: clamp(1.7rem, 5vw, 3.2rem) 1.25rem;
        border: 1px solid #E5E8ED;
        border-radius: 24px;
        background:
            radial-gradient(ellipse at 50% 0%, rgba(201, 164, 92, 0.15), transparent 58%),
            linear-gradient(145deg, #FFFFFF 0%, #F8FAFC 100%);
        box-shadow: 0 14px 36px rgba(23, 43, 77, 0.08);
        text-align: center;
    }

    .churniq-welcome-icon {
        display: grid;
        place-items: center;
        width: 68px;
        height: 68px;
        margin: 0 auto 1rem;
        border: 1px solid rgba(201, 164, 92, 0.42);
        border-radius: 22px;
        background: linear-gradient(145deg, #FFF9EC, #F5E9CE);
        box-shadow: 0 8px 18px rgba(143, 111, 53, 0.13);
        font-size: 2rem;
    }

    .churniq-welcome-eyebrow {
        margin: 0 0 0.45rem;
        color: #94733D;
        font-size: 0.74rem;
        font-weight: 800;
        letter-spacing: 0.15em;
        text-transform: uppercase;
    }

    .churniq-welcome h2 {
        margin: 0;
        color: #172B4D !important;
        font-size: clamp(2rem, 5vw, 2.8rem) !important;
        font-weight: 800 !important;
        letter-spacing: -0.045em;
    }

    .churniq-welcome h2 span {
        color: #B18A49;
    }

    .churniq-welcome-subtitle {
        margin: 0.65rem 0 0.45rem;
        color: #344967;
        font-size: clamp(1rem, 2vw, 1.18rem);
        font-weight: 650;
    }

    .churniq-welcome p.churniq-welcome-copy {
        display: block;
        max-width: 650px;
        margin: 0 auto;
        color: #60718A;
        font-size: 0.98rem;
        line-height: 1.7;
        text-align: center !important;
    }

    .st-key-churniq-suggestion-shap,
    .st-key-churniq-suggestion-analysis,
    .st-key-churniq-suggestion-model,
    .st-key-churniq-suggestion-retention {
        height: 100%;
    }

    .st-key-churniq-suggestion-shap [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-analysis [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-model [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-retention [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-shap[data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-analysis[data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-model[data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-retention[data-testid="stVerticalBlockBorderWrapper"] {
        height: 100%;
        border-color: #E5E8ED;
        border-radius: 16px;
        background: linear-gradient(160deg, #FFFFFF, #FBFCFE);
        box-shadow: 0 5px 16px rgba(23, 43, 77, 0.055);
        transition: border-color 180ms ease, box-shadow 180ms ease, transform 180ms ease;
    }

    .st-key-churniq-suggestion-shap:hover [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-analysis:hover [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-model:hover [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-retention:hover [data-testid="stVerticalBlockBorderWrapper"],
    .st-key-churniq-suggestion-shap[data-testid="stVerticalBlockBorderWrapper"]:hover,
    .st-key-churniq-suggestion-analysis[data-testid="stVerticalBlockBorderWrapper"]:hover,
    .st-key-churniq-suggestion-model[data-testid="stVerticalBlockBorderWrapper"]:hover,
    .st-key-churniq-suggestion-retention[data-testid="stVerticalBlockBorderWrapper"]:hover {
        border-color: rgba(177, 138, 73, 0.58);
        box-shadow: 0 11px 24px rgba(23, 43, 77, 0.10);
        transform: translateY(-3px);
    }

    .st-key-churniq-suggestion-shap .stButton > button,
    .st-key-churniq-suggestion-analysis .stButton > button,
    .st-key-churniq-suggestion-model .stButton > button,
    .st-key-churniq-suggestion-retention .stButton > button {
        min-height: 2.35rem;
        border-color: #D7C49D;
        background: #FFFDF8;
        color: #263A56 !important;
        box-shadow: none;
        font-size: 0.88rem;
    }

    .st-key-churniq-suggestion-shap .stButton > button *,
    .st-key-churniq-suggestion-analysis .stButton > button *,
    .st-key-churniq-suggestion-model .stButton > button *,
    .st-key-churniq-suggestion-retention .stButton > button * {
        color: #263A56 !important;
    }

    .st-key-churniq-suggestion-shap .stButton > button:hover,
    .st-key-churniq-suggestion-analysis .stButton > button:hover,
    .st-key-churniq-suggestion-model .stButton > button:hover,
    .st-key-churniq-suggestion-retention .stButton > button:hover {
        border-color: #B18A49;
        background: #F7F0E2;
        color: #172B4D !important;
        box-shadow: 0 4px 10px rgba(143, 111, 53, 0.12);
    }

    [data-testid="stChatInput"] {
        border: 1px solid #D9E1EC;
        border-radius: 16px;
        background: #FFFFFF;
        box-shadow: 0 5px 18px rgba(23, 43, 77, 0.07);
        transition: border-color 160ms ease, box-shadow 160ms ease;
    }

    [data-testid="stChatInput"]:focus-within {
        border-color: #B18A49;
        box-shadow: 0 0 0 3px rgba(177, 138, 73, 0.16), 0 7px 20px rgba(23, 43, 77, 0.08);
    }

    [data-testid="stChatInput"] textarea {
        color: #172B4D !important;
        caret-color: #94733D;
    }

    [data-testid="stChatInput"] textarea::placeholder {
        color: #718096 !important;
        opacity: 1;
    }

    @media (max-width: 700px) {
        .churniq-welcome {
            border-radius: 18px;
        }
    }

    @media (prefers-reduced-motion: reduce) {
        .st-key-churniq-suggestion-shap [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-churniq-suggestion-analysis [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-churniq-suggestion-model [data-testid="stVerticalBlockBorderWrapper"],
        .st-key-churniq-suggestion-retention [data-testid="stVerticalBlockBorderWrapper"] {
            transition: none;
        }
    }
    </style>
    """,
    unsafe_allow_html=True
)



st.title("💬 AI Chatbot")
st.caption(
    "Your intelligent assistant for the "
    "E-Commerce Customer Churn Predictor."
)

st.markdown("---")

# Initialize conversation history
if "chat_messages" not in st.session_state:
    st.session_state.chat_messages = []

suggested_prompt = st.session_state.pop("suggested_chat_prompt", None)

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

if not st.session_state.chat_messages and suggested_prompt is None:
    st.markdown(
        """
        <section class="churniq-welcome">
            <div class="churniq-welcome-icon" aria-hidden="true">🧠</div>
            <p class="churniq-welcome-eyebrow">AI-powered customer intelligence</p>
            <h2>Meet <span>ChurnIQ</span></h2>
            <p class="churniq-welcome-subtitle">Your thoughtful guide to customer churn.</p>
            <p class="churniq-welcome-copy">
                Welcome! Explore the signals behind customer behavior, understand
                model predictions, and discover practical ways to build lasting loyalty.
                Choose a topic to get started, or ask your own question below.
            </p>
        </section>
        """,
        unsafe_allow_html=True
    )

    def queue_suggestion(prompt):
        st.session_state["suggested_chat_prompt"] = prompt

    suggestion_rows = [
        [
            (
                "shap",
                "🧩",
                "Understand SHAP",
                "See how feature contributions explain a customer's churn prediction.",
                "Explain SHAP values in simple terms and how they explain an individual customer churn prediction.",
                "Ask about SHAP"
            ),
            (
                "analysis",
                "📊",
                "Customer Churn Analysis",
                "Explore the behaviors and patterns linked to customers leaving.",
                "Analyze the key customer churn patterns in this e-commerce dataset.",
                "Explore churn patterns"
            )
        ],
        [
            (
                "model",
                "🎯",
                "Model Insights",
                "Learn how the models compare and what their performance means.",
                "Summarize the churn models, how they are evaluated, and what their performance means.",
                "Explore model insights"
            ),
            (
                "retention",
                "💡",
                "Retention Strategies",
                "Find thoughtful ways to support customers at risk of churning.",
                "Suggest practical retention strategies for customers at high risk of churn.",
                "Explore retention ideas"
            )
        ]
    ]

    for suggestions in suggestion_rows:
        columns = st.columns(2, gap="medium")

        for column, suggestion in zip(columns, suggestions):
            card_key, icon, title, description, prompt, button_label = suggestion

            with column:
                with st.container(
                    border=True,
                    key=f"churniq-suggestion-{card_key}"
                ):
                    st.markdown(f"### {icon} {title}")
                    st.caption(description)
                    st.button(
                        button_label,
                        key=f"suggestion_prompt_{card_key}",
                        use_container_width=True,
                        on_click=queue_suggestion,
                        args=(prompt,)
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

if not user_input and suggested_prompt:
    user_input = suggested_prompt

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
                    f"{API_URL}/chatbot/chat",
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