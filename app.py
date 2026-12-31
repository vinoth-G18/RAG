
import streamlit as st

from rag_backend import build_rag_pipeline


st.set_page_config(
    page_title="PayPal FAQ Assistant",
    page_icon="💳",
    layout="centered"
)


@st.cache_resource
def load_pipeline():
    return build_rag_pipeline()


# Initialize backend
try:
    rag_pipeline = load_pipeline()

except Exception as e:
    st.error(f"Unable to initialize chatbot: {e}")
    st.stop()


# Interface
st.title("💳 PayPal FAQ Assistant")

st.caption(
    "Ask questions about PayPal payments, "
    "refunds and account issues."
)


# Chat history
if "messages" not in st.session_state:
    st.session_state.messages = []


# Clear conversation
if st.sidebar.button("Clear Chat"):
    st.session_state.messages = []
    st.rerun()


# Display only answers
for message in st.session_state.messages:

    with st.chat_message("assistant"):
        st.markdown(message["content"])


# User input
question = st.chat_input("Ask your PayPal question...")


if question:

    with st.chat_message("assistant"):

        with st.spinner("Searching PayPal FAQs..."):

            try:
                answer = rag_pipeline.ask(question)

            except Exception as e:
                answer = "Sorry, something went wrong."
                st.error(str(e))

        st.markdown(answer)

    # Store answer
    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
