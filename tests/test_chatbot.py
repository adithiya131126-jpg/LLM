"""Offline tests for provider request payloads and conversation history."""

from __future__ import annotations

import os
import io
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from contextlib import redirect_stdout

from src.llm_chat import chatbot


class ProviderRequestTests(unittest.TestCase):
    def test_gemini_request_maps_roles_and_system_instruction(self) -> None:
        client = Mock()
        client.models.generate_content.return_value = SimpleNamespace(text=" Gemini answer ")
        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Follow up"},
        ]

        answer = chatbot._make_gemini_reply(client, history)

        self.assertEqual(answer, "Gemini answer")
        client.models.generate_content.assert_called_once_with(
            model=chatbot.GEMINI_MODEL,
            contents=[
                {"role": "user", "parts": ["Hello"]},
                {"role": "model", "parts": ["Hi"]},
                {"role": "user", "parts": ["Follow up"]},
            ],
            config={"system_instruction": chatbot.SYSTEM_PROMPT},
        )

    def test_openai_request_includes_system_prompt_and_history(self) -> None:
        client = Mock()
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=" OpenAI answer "))]
        )
        history = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        answer = chatbot._make_openai_reply(client, history)

        self.assertEqual(answer, "OpenAI answer")
        client.chat.completions.create.assert_called_once_with(
            model=chatbot.OPENAI_MODEL,
            messages=[{"role": "system", "content": chatbot.SYSTEM_PROMPT}, *history],
        )

    def test_empty_provider_responses_are_rejected(self) -> None:
        gemini = Mock()
        gemini.models.generate_content.return_value = SimpleNamespace(text=None)
        openai = Mock()
        openai.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=None))]
        )

        with self.assertRaisesRegex(RuntimeError, "Gemini returned an empty response"):
            chatbot._make_gemini_reply(gemini, [{"role": "user", "content": "Hello"}])
        with self.assertRaisesRegex(RuntimeError, "OpenAI returned an empty response"):
            chatbot._make_openai_reply(openai, [{"role": "user", "content": "Hello"}])


class ChatLoopTests(unittest.TestCase):
    def test_startup_without_keys_exits_with_setup_instructions(self) -> None:
        output = io.StringIO()
        with patch.dict(os.environ, {}, clear=True), redirect_stdout(output):
            chatbot.run_chatbot()

        self.assertIn("No API keys are configured", output.getvalue())
        self.assertNotIn("Configuration error", output.getvalue())

    def test_menu_only_accepts_a_configured_provider(self) -> None:
        output = io.StringIO()
        with (
            patch.dict(os.environ, {"GEMINI_API_KEY": "mock-gemini-key"}, clear=True),
            patch("builtins.input", side_effect=["2", "1", "q"]),
            patch.object(chatbot, "_chat") as chat,
            redirect_stdout(output),
        ):
            chatbot.run_chatbot()

        chat.assert_called_once_with("gemini")
        self.assertIn("Please enter 1, 2, or q.", output.getvalue())

    def test_openai_chat_preserves_successful_turns(self) -> None:
        client = Mock()
        client.chat.completions.create.side_effect = [
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="First reply"))]),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Second reply"))]),
        ]
        with (
            patch.object(chatbot, "_create_client", return_value=client),
            patch("builtins.input", side_effect=["First question", "Second question", "/exit"]),
            patch("builtins.print"),
        ):
            chatbot._chat("openai")

        calls = client.chat.completions.create.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[1].kwargs["messages"],
            [
                {"role": "system", "content": chatbot.SYSTEM_PROMPT},
                {"role": "user", "content": "First question"},
                {"role": "assistant", "content": "First reply"},
                {"role": "user", "content": "Second question"},
            ],
        )

    def test_gemini_chat_preserves_successful_turns(self) -> None:
        client = Mock()
        client.models.generate_content.side_effect = [
            SimpleNamespace(text="First reply"),
            SimpleNamespace(text="Second reply"),
        ]
        with (
            patch.object(chatbot, "_create_client", return_value=client),
            patch("builtins.input", side_effect=["First question", "Second question", "/exit"]),
            patch("builtins.print"),
        ):
            chatbot._chat("gemini")

        calls = client.models.generate_content.call_args_list
        self.assertEqual(len(calls), 2)
        self.assertEqual(
            calls[1].kwargs["contents"],
            [
                {"role": "user", "parts": ["First question"]},
                {"role": "model", "parts": ["First reply"]},
                {"role": "user", "parts": ["Second question"]},
            ],
        )
        self.assertEqual(calls[1].kwargs["config"], {"system_instruction": chatbot.SYSTEM_PROMPT})

    def test_failed_request_does_not_remain_in_history(self) -> None:
        client = Mock()
        client.chat.completions.create.side_effect = [
            RuntimeError("safe mock failure"),
            SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered"))]),
        ]
        with (
            patch.object(chatbot, "_create_client", return_value=client),
            patch("builtins.input", side_effect=["Failed question", "Retry question", "/exit"]),
            patch("builtins.print"),
        ):
            chatbot._chat("openai")

        successful_messages = client.chat.completions.create.call_args_list[1].kwargs["messages"]
        self.assertNotIn("Failed question", [message["content"] for message in successful_messages])
        self.assertEqual(successful_messages[-1], {"role": "user", "content": "Retry question"})

    def test_missing_and_placeholder_keys_are_rejected_without_echoing(self) -> None:
        for variable in ("GEMINI_API_KEY", "OPENAI_API_KEY"):
            for value in (None, "your_test_placeholder"):
                environment = {} if value is None else {variable: value}
                with self.subTest(variable=variable, value="missing" if value is None else "placeholder"):
                    with patch.dict(os.environ, environment, clear=False):
                        if value is None:
                            os.environ.pop(variable, None)
                        with self.assertRaisesRegex(ValueError, variable):
                            chatbot._create_client("gemini" if variable.startswith("GEMINI") else "openai")

    def test_sdk_error_text_redacts_configured_api_keys(self) -> None:
        secret = "mock-secret-value"
        with patch.dict(os.environ, {"OPENAI_API_KEY": secret}, clear=False):
            message = chatbot._safe_error_message(RuntimeError(f"Rejected token {secret}"))

        self.assertNotIn(secret, message)
        self.assertIn("[REDACTED]", message)


if __name__ == "__main__":
    unittest.main()
