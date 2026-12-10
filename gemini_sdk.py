"""Simple Google Gemini SDK demo.

Loads GEMINI_API_KEY from .env, creates a genai.Client, asks a question,
and prints the model's response.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

load_dotenv(dotenv_path=Path(__file__).resolve().with_name(".env"))

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("Gemini API key is missing!")

# Step 3: Create Gemini client
client = genai.Client(api_key=api_key)

# Step 4: Ask a question
question = "Explain machine learning in simple words."

response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents=question,
)

print(response.text)