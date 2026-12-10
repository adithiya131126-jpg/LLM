"""Interactive command-line chatbot for Google Gemini and OpenAI."""

from __future__ import annotations

from pathlib import Path

from dotenv import load_dotenv

from src.llm_chat.chatbot import run_chatbot


def main() -> None:
    """Load local configuration and start the chatbot."""
    load_dotenv(dotenv_path=Path(__file__).resolve().with_name(".env"))
    run_chatbot()


if __name__ == "__main__":
    main()
