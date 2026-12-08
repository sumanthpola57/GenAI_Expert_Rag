from pathlib import Path
import os
from dotenv import load_dotenv

load_dotenv()

# Project folders, based on this config.py file's location
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATA_DIR.mkdir(exist_ok=True)

# Source page
SOURCE_URL = (
    "https://www.scaler.com/topics/"
    "generative-ai-interview-questions-answers/"
)

# Files created by your ingestion step
DATA_FILE_PATH = DATA_DIR / "generative_ai_interview_questions.md"
IMAGE_DIR = DATA_DIR / "images"

# API keys
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
JINA_API_KEY = os.getenv("JINA_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")

# Give this collection a name that describes its contents
QDRANT_COLLECTION_NAME = os.getenv(
    "QDRANT_COLLECTION_NAME",
    "scaler_genai_interview",
)

# Models
LLM_MODEL_NAME = "openai/gpt-oss-20b"
EMBEDDING_MODEL_NAME = "jina-embeddings-v2-base-en"

# Chunking and retrieval
CHUNK_SIZE = 500
CHUNK_OVERLAP = 60
TOP_K_RESULTS = 3

SYSTEM_PROMPT = """
You are an assistant answering questions about the Generative AI
interview guide. Use the retrieved page content as evidence.
If the retrieved content does not contain the answer, say you do not know.
Include the source URL or section when available.
""".strip()


def check_api_keys() -> None:
    required = {
        "GROQ_API_KEY": GROQ_API_KEY,
        "JINA_API_KEY": JINA_API_KEY,
        "QDRANT_URL": QDRANT_URL,
        "QDRANT_API_KEY": QDRANT_API_KEY,
    }
    missing = [name for name, value in required.items() if not value]
    if missing:
        raise ValueError(
            f"Missing environment variables: {', '.join(missing)}. "
            "Add them to your .env file."
        )