"""Step 1: load the Scaler article from the web page."""

from langchain_community.document_loaders import WebBaseLoader
from logger import get_logger
import config

logger = get_logger(__name__)   

def load_document(url: str = config.SOURCE_URL):
    """Load a web page and return its content as LangChain Documents.

    Each returned Document includes page metadata (including the source URL),
    which downstream chunking and retrieval code can preserve for citations.
    """
    logger.info(f"Loading the article from {url}...")
    loader = WebBaseLoader(
        web_paths=(url,),
        bs_get_text_kwargs={"separator": "\n", "strip": True},
    )
    documents = loader.load()
    logger.info("Loaded the article; returning it as a list of LangChain Documents. ")
    return 
