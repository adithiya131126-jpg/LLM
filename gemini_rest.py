"""REST API client for Google Gemini.

Calls the Gemini generateContent endpoint directly via HTTP, without the
official python SDK. Requires GEMINI_API_KEY in the environment (.env).
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().with_name(".env"))

GEMINI_MODEL = "gemini-2.5-flash"
GEMINI_API_URL = f"https://generativelanguage.googleapis.com/v1beta/models/{GEMINI_MODEL}:generateContent"


def gemini_rest_reply(prompt: str, api_key: str | None = None) -> str:
    """Send a single prompt to Gemini via the REST API and return the text.

    Args:
        prompt: The user message to send.
        api_key: Optional Gemini API key. Falls back to GEMINI_API_KEY env var.

    Returns:
        The model's text response.

    Raises:
        ValueError: If no API key is available.
        RuntimeError: If the API returns an error or empty response.
    """
    key = api_key or os.getenv("GEMINI_API_KEY", "").strip()
    if not key or key.lower().startswith(("your_", "put_your_", "placeholder")):
        raise ValueError("GEMINI_API_KEY is missing. Add it to .env.")

    headers = {"Content-Type": "application/json"}
    body = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1024},
    }

    response = requests.post(
        f"{GEMINI_API_URL}?key={key}",
        headers=headers,
        data=json.dumps(body),
        timeout=60,
    )
    if response.status_code != 200:
        raise RuntimeError(f"Gemini REST error {response.status_code}: {response.text}")

    payload = response.json()
    candidates = payload.get("candidates", [])
    if not candidates:
        raise RuntimeError("Gemini returned no candidates.")
    content = candidates[0].get("content", {})
    parts = content.get("parts", [])
    if not parts:
        raise RuntimeError("Gemini response has no text parts.")
    return parts[0].get("text", "").strip()


def main() -> None:
    """Run a tiny CLI demo of the Gemini REST client."""
    print("Gemini REST demo — type /exit to quit.")
    while True:
        try:
            user = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if user.lower() in {"/exit", "/quit", "/q"}:
            print("Goodbye!")
            return
        if not user:
            continue
        try:
            answer = gemini_rest_reply(user)
            print(f"\nAssistant: {answer}")
        except Exception as exc:  # noqa: BLE001 – surface friendly message to user
            print(f"\nRequest failed: {exc}")


if __name__ == "__main__":
    # If a prompt is passed as a command-line argument, send it once and exit.
    # Otherwise, run the interactive CLI demo.
    if len(sys.argv) > 1:
        prompt = " ".join(sys.argv[1:])
        try:
            answer = gemini_rest_reply(prompt)
            print(f"\nAssistant: {answer}")
        except Exception as exc:  # noqa: BLE001 – surface friendly message to user
            print(f"\nRequest failed: {exc}")
    else:
        main()