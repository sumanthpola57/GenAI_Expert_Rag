"""Check whether LangSmith tracing is enabled."""

import config
from logger import get_logger

logger = get_logger(__name__)


def setup_tracing() -> None:
    """Log the LangSmith tracing status."""
    tracing_enabled = (
        str(config.LANGSMITH_TRACING).strip().lower() == "true"
    )

    if tracing_enabled and config.LANGSMITH_API_KEY:
        logger.info(
            "LangSmith tracing is ON. Project: %s",
            config.LANGSMITH_PROJECT,
        )
    elif tracing_enabled:
        logger.warning(
            "LangSmith tracing was requested, but LANGSMITH_API_KEY is missing."
        )
    else:
        logger.info("LangSmith tracing is OFF.")