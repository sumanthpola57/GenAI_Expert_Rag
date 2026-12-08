"""Step 4: store document chunk embeddings in Qdrant."""

from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from logger import get_logger
import config
from embedding import get_embeddings_model

logger = get_logger(__name__)

def build_vector_store(chunks):
    """Embed chunks and upload them to the configured Qdrant collection."""
    logger.info(f"Building the Qdrant vector store with collection name {config.QDRANT_COLLECTION_NAME}.")
    embeddings_model = get_embeddings_model()
    vector_store = QdrantVectorStore.from_documents(
        documents=chunks,
        embedding=embeddings_model,
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY,
        collection_name=config.QDRANT_COLLECTION_NAME,
    )
    logger.info(f"Finished building the Qdrant vector store.")
    return vector_store


def load_vector_store():
    """Connect to an existing Qdrant collection."""
    embeddings_model = get_embeddings_model()
    logger.info(f"Loading the existing Qdrant collection with name {config.QDRANT_COLLECTION_NAME}.")
    return QdrantVectorStore.from_existing_collection(
        embedding=embeddings_model,
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY,
        collection_name=config.QDRANT_COLLECTION_NAME,
    )


def vector_store_exists() -> bool:
    """Return whether the configured collection exists in Qdrant."""
    client = QdrantClient(
        url=config.QDRANT_URL,
        api_key=config.QDRANT_API_KEY,
    )
    return client.collection_exists(config.QDRANT_COLLECTION_NAME)


def get_retriever(vector_store, k: int = config.TOP_K_RESULTS):
    """Return a retriever for the top-k matching chunks."""
    logger.info(f"Creating a retriever for the Qdrant collection with name {config.QDRANT_COLLECTION_NAME}, returning top {k} results.")
    return vector_store.as_retriever(search_kwargs={"k": k})
