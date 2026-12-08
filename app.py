"""Streamlit chat UI for the GenAI interview guide RAG assistant.

Run from the project folder with: streamlit run app.py
"""

from asyncio import log

import streamlit as st
from logger import get_logger


logger = get_logger(__name__)


from pipeline import ask, build_genai_assistant


st.set_page_config(
    page_title="GenAI Interview Guide Assistant",
    page_icon="🤖",
)

st.title("GenAI Interview Guide Assistant")
st.caption("Ask questions based on the indexed Scaler interview guide.")


@st.cache_resource(show_spinner=False)
def get_assistant():
    """Build the RAG assistant once and reuse it across Streamlit reruns."""
    return build_genai_assistant()


if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.subheader("About")
    st.write("Answers are generated using content retrieved from the article.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

question = st.chat_input("Ask about GenAI, RAG, embeddings, transformers...")

if question:
    logger.info(f"User asked a question: {question}")
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching the guide and preparing an answer..."):
                assistant = get_assistant()
                answer = ask(assistant, question)
                logger.info(f"Assistant answered the question: {answer}")
            st.markdown(answer)
            st.session_state.messages.append(
                {"role": "assistant", "content": answer}
            )
        except Exception:
            st.error(
                "The assistant could not answer right now. Check your API keys, "
                "Qdrant settings, installed packages, and terminal output, then retry."
            )
