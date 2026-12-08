"""Command-line demo for the GenAI interview guide assistant.

Run from the project folder with: python main.py
"""

from pipeline import ask, build_genai_assistant
from logger import get_logger

logger = get_logger(__name__)

def main():
    logger.info("CLI demo started: Building the GenAI interview guide assistant...")
    print("Building the GenAI interview guide assistant...")
    agent = build_genai_assistant()
    print("Assistant ready!\n")

    demo_questions = [
        "What is retrieval-augmented generation, and why use it?",
        "What is an embedding, in plain terms?",
        "How does a transformer use attention?",
    ]

    for question in demo_questions:
        print("=" * 60)
        print("QUESTION:", question)
        print("-" * 60)
        print("ANSWER:", ask(agent, question))
        print("=" * 60)
        print()
        logger.info(f"Answered question: {question}")


if __name__ == "__main__":
    main()
