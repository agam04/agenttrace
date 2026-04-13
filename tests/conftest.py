"""Shared pytest fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from agentrace.exporters.sqlite_exporter import SQLiteExporter
from agentrace.spans import Span, SpanType, Trace, TraceStatus


@pytest.fixture()
def tmp_db(tmp_path: Path) -> SQLiteExporter:
    """Return a fresh SQLiteExporter backed by a temp database."""
    return SQLiteExporter(db_path=str(tmp_path / "test.db"))


@pytest.fixture()
def sample_trace() -> Trace:
    """Return a completed Trace with two top-level spans."""
    trace = Trace(name="test_agent", input="hello world")
    span1 = Span(
        name="llm:gpt-4",
        span_type=SpanType.LLM,
        trace_id=trace.trace_id,
        model="gpt-4",
        provider="openai",
    )
    span1.set_tokens(input=100, output=50)
    span1.cost_usd = 0.009
    span1.set_output("The answer is 42.")
    span1.finish()

    span2 = Span(
        name="tool:search",
        span_type=SpanType.TOOL,
        trace_id=trace.trace_id,
        tool_name="search",
    )
    span2.set_output(["result 1", "result 2"])
    span2.finish()

    trace.spans = [span1, span2]
    trace.finish(TraceStatus.COMPLETED)
    return trace
