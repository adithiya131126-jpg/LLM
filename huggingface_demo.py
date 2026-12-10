"""Hugging Face inference demo.

Calls a text-generation model on the Hugging Face Inference API via HTTP.
Requires HF_TOKEN in the environment (.env). Falls back to a small public
model so no gated access is needed.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import requests
from dotenv import load_dotenv

load_dotenv(dotenv_path=Path(__file__).resolve().with_name(".env"))

HF_MODEL = "gpt2"
HF_API_URL = f"https://api-inference.huggingface.co/models/{HF_MODEL}"


def hf_generate(prompt: str, token: str | None = None, max_new_tokens: int = 100) -> str:
    """Send a prompt to a Hugging Face text-generation model and return text.

    Args:
        prompt: The text to complete.
        token: Optional Hugging Face user access token. Falls back to HF_TOKEN env var.
        max_new_tokens: Maximum number of new tokens to generate.

    Returns:
        The generated continuation text.

    Raises:
        ValueError: If no token is available.
        RuntimeError: If the API returns an error.
    """
    hf_token = token or os.getenv("HF_TOKEN", "").strip()
    if not hf_token or hf_token.lower().startswith(("your_", "put_your_", "placeholder")):
        raise ValueError("HF_TOKEN is missing. Add it to .env (optional for public models).")

    headers = {"Authorization": f"Bearer {hf_token}"}
    payload = {
        "inputs": prompt,
        "parameters": {"max_new_tokens": max_new_tokens, "return_full_text": False},
    }

    response = requests.post(HF_API_URL, headers=headers, data=json.dumps(payload), timeout=60)
    if response.status_code != 200:
        raise RuntimeError(f"Hugging Face error {response.status_code}: {response.text}")

    result = response.json()
    if isinstance(result, list) and result and "generated_text" in result[0]:
        return result[0]["generated_text"].strip()
    if isinstance(result, dict) and "generated_text" in result:
        return result["generated_text"].strip()
    raise RuntimeError(f"Unexpected Hugging Face response format: {result}")


def main() -> None:
    """Run a tiny CLI demo of the Hugging Face inference client."""
    print("Hugging Face demo — type /exit to quit.")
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
            answer = hf_generate(user)
            print(f"\nAssistant: {answer}")
        except Exception as exc:  # noqa: BLE001 – surface friendly message to user
            print(f"\nRequest failed: {exc}")


if __name__ == "__main__":
    main()