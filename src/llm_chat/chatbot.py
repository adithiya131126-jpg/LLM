"""Provider selection, configuration, and interactive chat loop."""

from __future__ import annotations

import os
from collections.abc import Callable

from google import genai
from openai import OpenAI

SYSTEM_PROMPT = "You are a helpful, clear, and concise assistant."
GEMINI_MODEL = "gemini-2.5-flash"
OPENAI_MODEL = "gpt-4o-mini"


def _get_provider_choice(available_providers: set[str]) -> str | None:
    """Ask which provider to use. Return None when the user exits."""
    while True:
        print("\nChoose a provider:")
        if "gemini" in available_providers:
            print("  1. Google Gemini")
        if "openai" in available_providers:
            print("  2. OpenAI")
        print("  q. Quit")
        choice = input("Your choice: ").strip().lower()
        if "gemini" in available_providers and choice in {"1", "gemini", "google"}:
            return "gemini"
        if "openai" in available_providers and choice in {"2", "openai"}:
            return "openai"
        if choice in {"q", "quit", "exit"}:
            return None
        print("Please enter 1, 2, or q.")


def _make_gemini_reply(client: genai.Client, history: list[dict[str, str]]) -> str:
    """Send the conversation to Gemini and return its text response."""
    contents = [
        {"role": "user" if item["role"] == "user" else "model", "parts": [item["content"]]}
        for item in history
    ]
    response = client.models.generate_content(
        model=GEMINI_MODEL,
        contents=contents,
        config={"system_instruction": SYSTEM_PROMPT},
    )
    answer = response.text
    if not answer:
        raise RuntimeError("Gemini returned an empty response.")
    return answer.strip()


def _make_openai_reply(client: OpenAI, history: list[dict[str, str]]) -> str:
    """Send the conversation to OpenAI and return its text response."""
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT}, *history],
    )
    answer = response.choices[0].message.content
    if not answer:
        raise RuntimeError("OpenAI returned an empty response.")
    return answer.strip()


def _create_client(provider: str) -> genai.Client | OpenAI:
    """Build the selected client after validating its environment key."""
    key_name = _key_name(provider)
    api_key = os.getenv(key_name, "").strip()
    if not api_key or api_key.lower().startswith(("your_", "put_your_", "placeholder")):
        raise ValueError(
            f"{key_name} is missing. Add your key to the .env file; see README.md."
        )
    if provider == "gemini":
        return genai.Client(api_key=api_key)
    return OpenAI(api_key=api_key)


def _key_name(provider: str) -> str:
    """Return the environment variable used by one supported provider."""
    if provider == "gemini":
        return "GEMINI_API_KEY"
    if provider == "openai":
        return "OPENAI_API_KEY"
    raise ValueError(f"Unsupported provider: {provider}")


def _has_api_key(provider: str) -> bool:
    """Check whether a provider has a non-placeholder key configured."""
    api_key = os.getenv(_key_name(provider), "").strip()
    return bool(api_key) and not api_key.lower().startswith(("your_", "put_your_", "placeholder"))


def _safe_error_message(error: Exception) -> str:
    """Return useful SDK error text without leaking configured API keys."""
    message = str(error)
    for key_name in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
        secret = os.getenv(key_name, "").strip()
        if secret:
            message = message.replace(secret, "[REDACTED]")
    return message


def _chat(provider: str) -> None:
    """Run one conversation with the selected provider."""
    try:
        client = _create_client(provider)
    except ValueError as error:
        print(f"Configuration error: {error}")
        return

    model = GEMINI_MODEL if provider == "gemini" else OPENAI_MODEL
    reply: Callable[[object, list[dict[str, str]]], str]
    reply = _make_gemini_reply if provider == "gemini" else _make_openai_reply
    history: list[dict[str, str]] = []
    print(f"\nChatting with {provider.title()} ({model}). Type /exit to return to provider selection.")

    while True:
        try:
            prompt = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nReturning to provider selection.")
            return
        if prompt.lower() in {"/exit", "/quit", "/q"}:
            return
        if not prompt:
            continue

        history.append({"role": "user", "content": prompt})
        try:
            answer = reply(client, history)
        except Exception as error:  # SDK errors vary by provider and version.
            history.pop()  # Keep conversation history consistent after a failed request.
            print(f"Request failed: {_safe_error_message(error)}")
            print("Check your API key, internet connection, model access, and provider status.")
            continue
        history.append({"role": "assistant", "content": answer})
        print(f"\nAssistant: {answer}")


def run_chatbot() -> None:
    """Run the provider-selection and conversation loop."""
    print("LLM API Chatbot")
    available_providers = {
        provider for provider in ("gemini", "openai") if _has_api_key(provider)
    }
    if not available_providers:
        print("No API keys are configured. Add GEMINI_API_KEY or OPENAI_API_KEY to .env, then run again.")
        return

    while True:
        try:
            provider = _get_provider_choice(available_providers)
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            return
        if provider is None:
            print("Goodbye!")
            return
        _chat(provider)
