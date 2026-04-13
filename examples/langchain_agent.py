"""Trace a LangChain agent using AgentraceCallbackHandler.

Requires: pip install langchain langchain-openai

Run with a real API key or use the mock below:
    python examples/langchain_agent.py
"""

from agentrace import configure
from agentrace.integrations.langchain_cb import AgentraceCallbackHandler

configure(export="console")


def demo_with_mock() -> None:
    """Demonstrate the callback handler with a minimal mock chain."""
    from uuid import uuid4

    handler = AgentraceCallbackHandler(trace_name="langchain_demo")

    # Simulate chain execution events
    run_id = uuid4()
    llm_run_id = uuid4()

    handler.on_chain_start(
        {"name": "SimpleChain"},
        {"input": "What is the capital of France?"},
        run_id=run_id,
    )
    handler.on_llm_start(
        {"name": "ChatOpenAI", "kwargs": {"model_name": "gpt-4"}},
        ["What is the capital of France?"],
        run_id=llm_run_id,
        parent_run_id=run_id,
    )

    # Simulate LLM response
    from unittest.mock import MagicMock
    llm_result = MagicMock()
    llm_result.llm_output = {"token_usage": {"prompt_tokens": 15, "completion_tokens": 8}}
    gen = MagicMock()
    gen.text = "The capital of France is Paris."
    llm_result.generations = [[gen]]

    handler.on_llm_end(llm_result, run_id=llm_run_id)
    handler.on_chain_end(
        {"output": "The capital of France is Paris."},
        run_id=run_id,
    )

    print("\nAnswer: The capital of France is Paris.")


if __name__ == "__main__":
    demo_with_mock()
