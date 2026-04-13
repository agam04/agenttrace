"""Tests for the span data model."""

from __future__ import annotations

import time

import pytest

from agentrace.spans import Span, SpanEvent, SpanStatus, SpanType, Trace, TraceStatus


class TestSpanCreation:
    def test_defaults(self) -> None:
        span = Span(name="test", span_type=SpanType.CUSTOM, trace_id="trace-1")
        assert span.status == SpanStatus.RUNNING
        assert span.children == []
        assert span.events == []
        assert span.span_id is not None

    def test_finish_sets_duration(self) -> None:
        span = Span(name="test", span_type=SpanType.CUSTOM, trace_id="trace-1")
        time.sleep(0.01)
        span.finish()
        assert span.duration_ms > 0
        assert span.end_time is not None
        assert span.status == SpanStatus.OK

    def test_finish_error(self) -> None:
        span = Span(name="test", span_type=SpanType.CUSTOM, trace_id="trace-1")
        err = ValueError("something broke")
        span.finish_error(err)
        assert span.status == SpanStatus.ERROR
        assert span.error_message == "something broke"
        assert span.error_type == "ValueError"

    def test_set_tokens(self) -> None:
        span = Span(name="llm", span_type=SpanType.LLM, trace_id="trace-1")
        span.set_tokens(input=100, output=50)
        assert span.input_tokens == 100
        assert span.output_tokens == 50
        assert span.total_tokens == 150

    def test_set_tokens_explicit_total(self) -> None:
        span = Span(name="llm", span_type=SpanType.LLM, trace_id="trace-1")
        span.set_tokens(input=100, output=50, total=200)
        assert span.total_tokens == 200

    def test_add_event(self) -> None:
        span = Span(name="test", span_type=SpanType.CUSTOM, trace_id="trace-1")
        event = span.add_event("prompt_sent", model="gpt-4")
        assert isinstance(event, SpanEvent)
        assert event.name == "prompt_sent"
        assert event.attributes["model"] == "gpt-4"
        assert len(span.events) == 1


class TestTraceModel:
    def test_trace_defaults(self) -> None:
        trace = Trace(name="agent")
        assert trace.status == TraceStatus.RUNNING
        assert trace.spans == []
        assert trace.trace_id is not None

    def test_finish_aggregates_tokens(self) -> None:
        trace = Trace(name="agent")
        span = Span(name="llm", span_type=SpanType.LLM, trace_id=trace.trace_id)
        span.set_tokens(input=100, output=50)
        span.cost_usd = 0.009
        span.finish()
        trace.spans = [span]
        trace.finish()

        assert trace.total_tokens == 150
        assert trace.total_cost_usd == pytest.approx(0.009)
        assert trace.total_duration_ms > 0
        assert trace.status == TraceStatus.COMPLETED

    def test_nested_span_aggregation(self) -> None:
        trace = Trace(name="agent")
        parent = Span(name="chain", span_type=SpanType.CHAIN, trace_id=trace.trace_id)
        child = Span(name="llm", span_type=SpanType.LLM, trace_id=trace.trace_id)
        child.set_tokens(input=50, output=25)
        child.cost_usd = 0.005
        child.finish()
        parent.children = [child]
        parent.finish()
        trace.spans = [parent]
        trace.finish()

        assert trace.total_tokens == 75
        assert trace.total_cost_usd == pytest.approx(0.005)

    def test_all_spans_flat(self) -> None:
        trace = Trace(name="agent")
        parent = Span(name="chain", span_type=SpanType.CHAIN, trace_id=trace.trace_id)
        child = Span(name="llm", span_type=SpanType.LLM, trace_id=trace.trace_id)
        parent.children = [child]
        trace.spans = [parent]

        all_spans = trace._all_spans()
        assert len(all_spans) == 2
        assert parent in all_spans
        assert child in all_spans
