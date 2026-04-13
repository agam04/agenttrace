"""Auto-instrumentation integrations for LLM providers and frameworks."""

from agentrace.integrations.anthropic_wrapper import patch_anthropic, unpatch_anthropic
from agentrace.integrations.openai_wrapper import patch_openai, unpatch_openai

__all__ = ["patch_openai", "unpatch_openai", "patch_anthropic", "unpatch_anthropic"]
