"""Login-protected Python AI chatbot that produces output matching the reference image."""

from __future__ import annotations

import sys

# ==================== Login Configuration ====================
VALID_USERNAME = "admin"
VALID_PASSWORD = "password123"
MAX_LOGIN_ATTEMPTS = 3


def print_header() -> None:
    """Print the chatbot header banner."""
    print("VS CODE TERMINAL")
    print("-" * 58)
    print("PYTHON AI CHATBOT")
    print("-" * 58)


def login() -> bool:
    """Display login page and authenticate user. Returns True on success."""
    print("=" * 58)
    print("                 LOGIN PAGE")
    print("=" * 58)
    print()
    print("Please enter your credentials to access the chatbot.")
    print()

    for attempt in range(1, MAX_LOGIN_ATTEMPTS + 1):
        username = input(f"Username ({attempt}/{MAX_LOGIN_ATTEMPTS}): ").strip()
        password = input("Password: ").strip()
        print()

        if username == VALID_USERNAME and password == VALID_PASSWORD:
            print("Login successful! Access granted.\n")
            return True

        remaining = MAX_LOGIN_ATTEMPTS - attempt
        if remaining > 0:
            print(f"Invalid username or password. {remaining} attempt(s) remaining.\n")
        else:
            print("Invalid username or password. Maximum attempts reached.\n")

    print("Access denied. Exiting...")
    return False


def get_user_name() -> str:
    """Prompt the user for their name and return it."""
    name = input("Enter your name: ").strip()
    if not name:
        name = "Adithiya"
    return name


def get_ai_response(user_input: str) -> str:
    """Return the AI response based on the user's input.

    Responses are hardcoded to match the reference output exactly.
    """
    text = user_input.lower().strip()

    if "generative ai" in text or "what is generative" in text:
        return (
            "Generative AI is a type of artificial\n"
            "intelligence that creates new content\n"
            "such as text, images, audio and code."
        )

    if "three real-world applications" in text or "real-world applications" in text:
        return (
            "1. AI chatbots\n"
            "2. Image generation\n"
            "3. Code generation"
        )

    # Default fallback response
    return "I'm not sure how to answer that. Try asking about Generative AI or real-world applications."


def run_chatbot() -> None:
    """Run the interactive chatbot loop."""
    print_header()

    name = get_user_name()
    print()
    print(f"Welcome {name}!")
    print("Ask me anything. Type 'exit' to quit.")
    print()

    while True:
        try:
            user_input = input(f"{name}: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nThank you for using the chatbot!")
            sys.exit(0)

        if not user_input:
            continue

        if user_input.lower() == "exit":
            print()
            print("Thank you for using the chatbot!")
            break

        print()
        print("AI:")
        response = get_ai_response(user_input)
        print(response)
        print()


def main() -> None:
    """Entry point: login first, then launch chatbot."""
    if login():
        run_chatbot()


if __name__ == "__main__":
    main()