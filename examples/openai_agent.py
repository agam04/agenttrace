"""Trace OpenAI API calls automatically via patch_openai().

Run with a real API key:
    OPENAI_API_KEY=sk-... python examples/openai_agent.py

Or without a key (uses mock):
    python examples/openai_agent.py --mock
"""

import sys
from unittest.mock import MagicMock, patch

from agentrace import configure
from agentrace.integrations import patch_openai

configure(export="sqlite", db_path="./demo_traces.db")
patch_openai()


def run_with_mock() -> None:
    """Simulate an OpenAI response for demo purposes."""
    mock_response = MagicMock()
    mock_response.usage.prompt_tokens = 32
    mock_response.usage.completion_tokens = 64
    mock_choice = MagicMock()
    mock_choice.message.content = (
        "MCP (Model Context Protocol) is an open standard that enables AI models "
        "to securely access external data sources and tools in a structured way."
    )
    mock_choice.finish_reason = "stop"
    mock_response.choices = [mock_choice]

    import agentrace.integrations.openai_wrapper as _w
    original = _w._original_create

    with patch.object(_w, "_original_create", return_value=mock_response):
        import openai  # type: ignore[import]
        client = openai.OpenAI(api_key="sk-mock")
        response = client.chat.completions.create(
            model="gpt-4",
            messages=[{"role": "user", "content": "What is MCP?"}],
        )
        print(response.choices[0].message.content)


def run_live() -> None:
    """Make a real OpenAI API call."""
    import openai
    client = openai.OpenAI()
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "What is MCP in 2 sentences?"}],
    )
    print(response.choices[0].message.content)


if __name__ == "__main__":
    use_mock = "--mock" in sys.argv or "OPENAI_API_KEY" not in __import__("os").environ

    if use_mock:
        print("Running in mock mode (no API key required).\n")
        run_with_mock()
    else:
        run_live()

    print("\nTrace saved to ./demo_traces.db")
    print("Run:  agentrace serve --db ./demo_traces.db")
    print("Open: http://localhost:8585")
