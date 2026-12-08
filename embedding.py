"""Step 3: create the Jina text embedding model."""

from multiprocessing import get_logger

from langchain_community.embeddings import JinaEmbeddings
from logger import get_logger
import config

logger = get_logger(__name__)


def get_embeddings_model():
    """Return the configured Jina embeddings model."""
    if not config.JINA_API_KEY:
        raise ValueError("Missing JINA_API_KEY. Add it to your .env file.")

    logger.info(
        f"Creating Jina embeddings model with name {config.EMBEDDING_MODEL_NAME} and JINA_API_KEY from environment."
    )
    return JinaEmbeddings(
        model_name=config.EMBEDDING_MODEL_NAME,
        jina_api_key=config.JINA_API_KEY,
    )
