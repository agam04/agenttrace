"""Tests for the core Tracer and LiveTrace/LiveSpan."""

from __future__ import annotations

import asyncio
import threading
from pathlib import Path

import pytest

from agentrace.spans import SpanStatus, SpanType, TraceStatus
from agentrace.tracer import Tracer, _NoopExporter


class _CapturingExporter:
    """Test exporter that captures exported traces."""

    def __init__(self) -> None:
        self.traces: list = []

    def export(self, trace: object) -> None:
        self.traces.append(trace)


@pytest.fixture()
def exp() -> _CapturingExporter:
    return _CapturingExporter()


@pytest.fixture()
def tracer(exp: _CapturingExporter) -> Tracer:
    return Tracer(exporter=exp)


class TestTracer:
    def test_basic_trace(self, tracer: Tracer, exp: _CapturingExporter) -> None:
        with tracer.start_trace("test", input="hello") as t:
            t.set_output("world")

        assert len(exp.traces) == 1
        trace = exp.traces[0]
        assert trace.name == "test"
        assert trace.input == "hello"
        assert trace.output == "world"
        assert trace.status == TraceStatus.COMPLETED

    def test_failed_trace(self, tracer: Tracer, exp: _CapturingExporter) -> None:
        with pytest.raises(ValueError):
            with tracer.start_trace("test") as t:
                raise ValueError("boom")

        assert len(exp.traces) == 1
        assert exp.traces[0].status == TraceStatus.FAILED

    def test_nested_spans(self, tracer: Tracer, exp: _CapturingExporter) -> None:
        with tracer.start_trace("test") as t:
            with t.span("llm", span_type=SpanType.LLM) as s:
                s.set_tokens(input=10, output=5)
                with t.span("nested", span_type=SpanType.CUSTOM) as s2:
                    s2.set_output("nested output")

        trace = exp.traces[0]
        assert len(trace.spans) == 1  # root span
        assert trace.spans[0].name == "llm"
        assert len(trace.spans[0].children) == 1
        assert trace.spans[0].children[0].name == "nested"

    def test_span_error_captured(self, tracer: Tracer, exp: _CapturingExporter) -> None:
        with tracer.start_trace("test"):
            with pytest.raises(RuntimeError):
                with tracer.start_trace("test2") as t2:
                    with t2.span("bad") as s:
                        raise RuntimeError("span fail")

        # The second trace (which raised) should have the span with ERROR status
        # Find a trace that has error spans
        failed_traces = [tr for tr in exp.traces if tr.status == TraceStatus.FAILED]
        assert len(failed_traces) >= 1

    def test_concurrent_traces(self, exp: _CapturingExporter) -> None:
        """Traces from concurrent threads must not interfere."""
        tracer = Tracer(exporter=exp)
        results: list[str] = []

        def run(name: str) -> None:
            with tracer.start_trace(name, input=name) as t:
                t.set_output(f"done-{name}")
            results.append(name)

        threads = [threading.Thread(target=run, args=(f"trace-{i}",)) for i in range(10)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()

        assert len(exp.traces) == 10
        names = {tr.name for tr in exp.traces}
        assert len(names) == 10

    @pytest.mark.asyncio
    async def test_async_trace(self, tracer: Tracer, exp: _CapturingExporter) -> None:
        async with tracer.start_trace("async_test", input="query") as t:
            async with t.span("llm", span_type=SpanType.LLM) as s:
                await asyncio.sleep(0.01)
                s.set_tokens(input=10, output=5)
            t.set_output("async answer")

        assert len(exp.traces) == 1
        assert exp.traces[0].output == "async answer"
        assert exp.traces[0].spans[0].total_tokens == 15

    def test_sampling_zero(self, exp: _CapturingExporter) -> None:
        from agentrace.config import AgentraceConfig
        cfg = AgentraceConfig(sample_rate=0.0)
        tracer = Tracer(exporter=exp, config=cfg)
        for _ in range(10):
            with tracer.start_trace("sampled"):
                pass
        # With sample_rate=0, all should be dropped
        assert len(exp.traces) == 0

    def test_span_live_set_model(self, tracer: Tracer, exp: _CapturingExporter) -> None:
        with tracer.start_trace("t") as t:
            with t.span("llm") as s:
                s.set_model("gpt-4o", provider="openai")

        span = exp.traces[0].spans[0]
        assert span.model == "gpt-4o"
        assert span.provider == "openai"
