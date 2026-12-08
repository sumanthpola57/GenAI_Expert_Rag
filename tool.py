"""Step 5: expose the article retriever as a tool the agent can call."""

from langchain_core.tools import tool
from logger import get_logger
import config   

logger = get_logger(__name__)


def create_search_tool(retriever):
    """Return a tool that searches the indexed GenAI interview article."""

    @tool
    def search_genai_interview_guide(question: str) -> str:
        """Search the GenAI interview guide for relevant questions and answers.

        Search topics include GenAI fundamentals, LLMs, transformers, prompts,
        embeddings, RAG, fine-tuning, evaluation, deployment, and scenarios.
        """
        logger.info(f"Searching the GenAI interview guide for question: {question}")
        matching_chunks = retriever.invoke(question)
        if not matching_chunks:
            logger.info("No relevant content was found in the indexed article.")
            return "No relevant content was found in the indexed article."

        
        logger.info(f"Found {len(matching_chunks)} matching chunks in the indexed article.")
        results = []
        for chunk in matching_chunks:
            source = chunk.metadata.get("source", "")
            section = chunk.metadata.get("section", "")
            citation = " | ".join(value for value in (section, source) if value)
            content = chunk.page_content
            results.append(f"Source: {citation}\n{content}" if citation else content)

        return "\n\n---\n\n".join(results)

    return search_genai_interview_guide
