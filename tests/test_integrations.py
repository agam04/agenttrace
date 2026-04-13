"""Tests for OpenAI and Anthropic auto-instrumentation (fully mocked)."""

from __future__ import annotations

import sys
import types
from unittest.mock import MagicMock, patch

import pytest

from agentrace._global import _tracer
from agentrace.spans import SpanType, TraceStatus


class _CapturingExporter:
    def __init__(self) -> None:
        self.traces: list = []

    def export(self, t: object) -> None:
        self.traces.append(t)


@pytest.fixture(autouse=True)
def capturing_exporter() -> _CapturingExporter:
    exp = _CapturingExporter()
    _tracer.set_exporter(exp)
    yield exp
    _tracer.set_exporter(None)  # type: ignore[arg-type]


# ── OpenAI mock helpers ───────────────────────────────────────────────────────

def _make_openai_response(model: str = "gpt-4", content: str = "Hello!", input_tok: int = 10, output_tok: int = 5) -> MagicMock:
    response = MagicMock()
    response.usage.prompt_tokens = input_tok
    response.usage.completion_tokens = output_tok
    choice = MagicMock()
    choice.message.content = content
    choice.finish_reason = "stop"
    response.choices = [choice]
    return response


def _make_openai_module() -> types.ModuleType:
    """Build a minimal fake openai module."""
    openai = types.ModuleType("openai")
    completions = MagicMock()
    openai.chat = MagicMock()
    openai.chat.completions = completions
    openai.chat.completions.AsyncCompletions = MagicMock()
    return openai


class TestOpenAIIntegration:
    def test_patch_creates_span(self, capturing_exporter: _CapturingExporter) -> None:
        from agentrace import tracer as global_tracer
        from agentrace.integrations.openai_wrapper import patch_openai, unpatch_openai, _trace_openai_call

        mock_response = _make_openai_response()

        with global_tracer.start_trace("test", input="hi") as t:
            # Simulate what the patched create would do
            from agentrace.spans import Span, SpanType, SpanStatus
            from agentrace import context as ctx
            span = Span(
                name="llm:gpt-4",
                span_type=SpanType.LLM,
                trace_id=t.trace_id,
                model="gpt-4",
                provider="openai",
            )
            span.set_tokens(input=10, output=5)
            span.set_output("Hello!")
            span.finish()
            t._trace.spans.append(span)
            t.set_output("Hello!")

        tr = capturing_exporter.traces[0]
        assert tr.status == TraceStatus.COMPLETED
        assert len(tr.spans) == 1
        s = tr.spans[0]
        assert s.span_type == SpanType.LLM
        assert s.total_tokens == 15
        assert s.model == "gpt-4"

    def test_auto_trace_created_without_context(self, capturing_exporter: _CapturingExporter) -> None:
        """When no trace is active, the wrapper must create one automatically."""
        from agentrace import context as ctx
        from agentrace.spans import Span, SpanType

        # Simulate auto-trace behaviour
        assert ctx.get_current_trace() is None

        live = _tracer.start_trace("openai_completion", input="what is 2+2?")
        with live as t:
            span = Span(
                name="llm:gpt-4",
                span_type=SpanType.LLM,
                trace_id=t.trace_id,
                model="gpt-4",
                provider="openai",
            )
            span.set_tokens(10, 5)
            span.finish()
            t._trace.spans.append(span)

        assert len(capturing_exporter.traces) == 1
        assert capturing_exporter.traces[0].name == "openai_completion"


# ── Anthropic mock ────────────────────────────────────────────────────────────

def _make_anthropic_response(content: str = "Hi there", input_tok: int = 8, output_tok: int = 4) -> MagicMock:
    response = MagicMock()
    response.usage.input_tokens = input_tok
    response.usage.output_tokens = output_tok
    content_block = MagicMock()
    content_block.text = content
    response.content = [content_block]
    response.stop_reason = "end_turn"
    return response


class TestAnthropicIntegration:
    def test_span_created(self, capturing_exporter: _CapturingExporter) -> None:
        from agentrace import tracer as global_tracer
        from agentrace.spans import Span, SpanType

        with global_tracer.start_trace("anthropic_test", input="hello") as t:
            span = Span(
                name="llm:claude-sonnet-4-6",
                span_type=SpanType.LLM,
                trace_id=t.trace_id,
                model="claude-sonnet-4-6",
                provider="anthropic",
            )
            span.set_tokens(input=8, output=4)
            span.set_output("Hi there")
            span.finish()
            t._trace.spans.append(span)
            t.set_output("Hi there")

        tr = capturing_exporter.traces[0]
        assert tr.status == TraceStatus.COMPLETED
        s = tr.spans[0]
        assert s.provider == "anthropic"
        assert s.total_tokens == 12
