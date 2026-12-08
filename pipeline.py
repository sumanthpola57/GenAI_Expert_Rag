"""Connect the ingestion, retrieval, and agent components."""

import config
from agent import create_genai_agent
from document_loader import load_document
from llm import get_llm
from splitting import split_into_chunks
from tool import create_search_tool
from vectore import (
    build_vector_store,
    get_retriever,
    load_vector_store,
    vector_store_exists,
)
from logger import get_logger

logger = get_logger(__name__)


def build_vector_store_for_page(url: str = config.SOURCE_URL):
    """Load and index the article, or connect to its existing Qdrant collection."""
    config.check_api_keys()

    if vector_store_exists():
        print("Found the Qdrant collection; reusing it.")
        logger.info("Found the Qdrant collection; reusing it.")
        return load_vector_store()

    print(f"Loading article from {url}...")
    logger.info(f"Loading article from {url}...")
    documents = load_document(url)
    chunks = split_into_chunks(documents)
    print(f"Loaded {len(documents)} document(s) and split them into {len(chunks)} chunks.")

    vector_store = build_vector_store(chunks)
    print("Uploaded the article chunks to Qdrant.")
    return vector_store


def build_genai_assistant(url: str = config.SOURCE_URL):
    """Build the RAG agent, ready to answer questions about the article."""
    logger.info(f"Building the GenAI assistant for the article at {url}.")
    vector_store = build_vector_store_for_page(url)
    retriever = get_retriever(vector_store)
    search_tool = create_search_tool(retriever)
    llm = get_llm()
    logger.info("Finished building the GenAI assistant.")
    return create_genai_agent(llm, [search_tool])


def ask(agent, question: str) -> str:
    """Ask the agent a question and return its final text response."""
    logger.info(f"Asking the agent a question: {question}")
    response = agent.invoke(
        {"messages": [{"role": "user", "content": question}]}
    )
    answer = response["messages"][-1].content
    logger.info(f"Received the agent's response: {answer}")
    return answer
