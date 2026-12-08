"""Step 6: connect to the Groq chat model."""

from langchain_groq import ChatGroq
from logger import get_logger

import config

logger = get_logger(__name__)


def get_llm():
    """Return the configured Groq chat model."""
    if not config.GROQ_API_KEY:
        raise ValueError("Missing GROQ_API_KEY. Add it to your .env file.")
    logger.info(
        f"Creating Groq chat model with name {config.LLM_MODEL_NAME} and GROQ_API_KEY from environment."
    )
    return ChatGroq(
        model=config.LLM_MODEL_NAME,
        api_key=config.GROQ_API_KEY,
        temperature=0,
    )
