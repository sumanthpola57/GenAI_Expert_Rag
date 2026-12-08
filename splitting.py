"""Step 2: split loaded documents into searchable chunks."""

from langchain_text_splitters import RecursiveCharacterTextSplitter
from logger import get_logger

import config


logger = get_logger(__name__)


def split_into_chunks(documents):
    """Split LangChain Documents into small, overlapping chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
    )
    chunks = text_splitter.split_documents(documents)
    logger.info(f"Split the article into {len(chunks)} chunks.")
    return chunks
