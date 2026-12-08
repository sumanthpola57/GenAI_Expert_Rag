"""Step 7: connect the LLM and search tools in a LangChain agent."""

from langchain.agents import create_agent
from logger import get_logger
import config

logger = get_logger(__name__)


def create_genai_agent(llm, tools):
    """Create an agent that answers using the supplied search tools."""
    logger.info("Creating the GenAI agent.")
    agent = create_agent(
        model=llm,
        tools=tools,
        system_prompt=config.SYSTEM_PROMPT,
    )
    logger.info("Finished creating the GenAI agent.")
    return agent
