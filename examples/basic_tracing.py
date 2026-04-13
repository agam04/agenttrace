"""Minimal example: trace a simple function and see it in the terminal."""

from agentrace import configure, trace

configure(export="console")


@trace(name="hello_agent")
def greet(name: str) -> str:
    """Return a greeting."""
    return f"Hello, {name}!"


if __name__ == "__main__":
    result = greet("World")
    print(result)
