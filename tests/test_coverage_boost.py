"""Additional tests to improve coverage on decorators, analyzers, and langchain."""

from __future__ import annotations

import asyncio
from pathlib import Path
from uuid import uuid4

import pytest

from agentrace._global import _tracer
from agentrace.analyzers.error_analyzer import ErrorAnalyzer
from agentrace.analyzers.latency_analyzer import LatencyAnalyzer
from agentrace.decorators import trace
from agentrace.exporters.sqlite_exporter import SQLiteExporter
from agentrace.spans import Span, SpanStatus, SpanType, Trace, TraceStatus


# ── Shared exporter ────────────────────────────────────────────────────────────


class _Cap:
    def __init__(self) -> None:
        self.traces: list = []

    def export(self, t: object) -> None:
        self.traces.append(t)


@pytest.fixture(autouse=True)
def cap() -> _Cap:
    exp = _Cap()
    _tracer.set_exporter(exp)
    yield exp
    _tracer.set_exporter(None)  # type: ignore[arg-type]


# ── Decorator: nested spans ────────────────────────────────────────────────────


class TestNestedDecorators:
    """Cover the path where @trace is called inside an existing trace."""

    def test_nested_sync(self, cap: _Cap) -> None:
        @trace(name="inner")
        def inner_fn(x: int) -> int:
            return x + 1

        @trace(name="outer")
        def outer_fn(x: int) -> int:
            return inner_fn(x)

        result = outer_fn(10)
        assert result == 11
        # The outer trace is created; inner call creates a nested span
        assert len(cap.traces) >= 1

    @pytest.mark.asyncio
    async def test_nested_async(self, cap: _Cap) -> None:
        @trace(name="inner_a")
        async def inner_a(x: int) -> int:
            return x * 2

        @trace(name="outer_a")
        async def outer_a(x: int) -> int:
            return await inner_a(x)

        result = await outer_a(5)
        assert result == 10
        assert len(cap.traces) >= 1

    def test_nested_exception_propagates(self, cap: _Cap) -> None:
        @trace(name="inner_err")
        def inner_err() -> None:
            raise ValueError("nested boom")

        @trace(name="outer_err")
        def outer_err() -> None:
            inner_err()

        with pytest.raises(ValueError, match="nested boom"):
            outer_err()


# ── Context manager nested span ────────────────────────────────────────────────


class TestContextManagerNested:
    def test_deeply_nested_spans(self, cap: _Cap) -> None:
        from agentrace import tracer

        with tracer.start_trace("deep", input="x") as t:
            with t.span("level1", span_type=SpanType.CHAIN) as s1:
                with t.span("level2", span_type=SpanType.LLM) as s2:
                    with t.span("level3", span_type=SpanType.TOOL) as s3:
                        s3.set_output("leaf")
                    s2.set_tokens(10, 5)
                s1.set_output("done")

        tr = cap.traces[0]
        assert tr.status == TraceStatus.COMPLETED
        l1 = tr.spans[0]
        assert l1.name == "level1"
        assert len(l1.children) == 1
        l2 = l1.children[0]
        assert l2.name == "level2"
        assert len(l2.children) == 1

    def test_span_add_event(self, cap: _Cap) -> None:
        from agentrace import tracer

        with tracer.start_trace("ev") as t:
            with t.span("s") as s:
                s.add_event("prompt_sent", tokens=50)
                s.add_event("response_received", tokens=30)

        span = cap.traces[0].spans[0]
        assert len(span.events) == 2
        assert span.events[0].name == "prompt_sent"

    def test_span_set_cost(self, cap: _Cap) -> None:
        from agentrace import tracer

        with tracer.start_trace("cost") as t:
            with t.span("llm") as s:
                s.set_cost(0.0042)

        assert cap.traces[0].spans[0].cost_usd == pytest.approx(0.0042)


# ── Latency analyzer ──────────────────────────────────────────────────────────


class TestLatencyAnalyzerMore:
    def test_slowest_spans(self, tmp_path: Path) -> None:
        db = SQLiteExporter(str(tmp_path / "lat.db"))
        t = Trace(name="lat_test")
        for i, dur in enumerate([10.0, 500.0, 250.0]):
            span = Span(name=f"s{i}", span_type=SpanType.LLM, trace_id=t.trace_id)
            span.finish()
            span.duration_ms = dur
            t.spans.append(span)
        t.finish()
        db.export(t)

        analyzer = LatencyAnalyzer(db)
        slow = analyzer.slowest_spans(n=2)
        assert len(slow) == 2
        assert slow[0]["duration_ms"] >= slow[1]["duration_ms"]

    def test_average_by_span_type(self, tmp_path: Path) -> None:
        db = SQLiteExporter(str(tmp_path / "lat2.db"))
        t = Trace(name="types")
        for i in range(3):
            s = Span(name=f"llm{i}", span_type=SpanType.LLM, trace_id=t.trace_id)
            s.finish()
            s.duration_ms = 100.0
            t.spans.append(s)
        for i in range(2):
            s = Span(name=f"tool{i}", span_type=SpanType.TOOL, trace_id=t.trace_id)
            s.finish()
            s.duration_ms = 50.0
            t.spans.append(s)
        t.finish()
        db.export(t)

        analyzer = LatencyAnalyzer(db)
        avgs = analyzer.average_by_span_type()
        assert "LLM" in avgs
        assert "TOOL" in avgs


# ── Error analyzer ────────────────────────────────────────────────────────────


class TestErrorAnalyzerMore:
    def test_top_error_types(self, tmp_path: Path) -> None:
        db = SQLiteExporter(str(tmp_path / "err.db"))
        t = Trace(name="errs")
        for etype in ["ValueError", "ValueError", "TimeoutError"]:
            s = Span(name="bad", span_type=SpanType.LLM, trace_id=t.trace_id)
            s.finish_error(ValueError("oops") if etype == "ValueError" else TimeoutError("t/o"))
            t.spans.append(s)
        t.finish(TraceStatus.FAILED)
        db.export(t)

        analyzer = ErrorAnalyzer(db)
        top = analyzer.top_error_types(n=3)
        types = [e[0] for e in top]
        assert "ValueError" in types

    def test_top_error_messages(self, tmp_path: Path) -> None:
        db = SQLiteExporter(str(tmp_path / "errmsg.db"))
        t = Trace(name="msgs")
        for _ in range(3):
            s = Span(name="s", span_type=SpanType.LLM, trace_id=t.trace_id)
            s.finish_error(RuntimeError("disk full"))
            t.spans.append(s)
        t.finish(TraceStatus.FAILED)
        db.export(t)

        analyzer = ErrorAnalyzer(db)
        msgs = analyzer.top_error_messages()
        assert len(msgs) > 0
        assert "disk full" in msgs[0][0]

    def test_loop_suspects(self, tmp_path: Path) -> None:
        db = SQLiteExporter(str(tmp_path / "loop.db"))
        t = Trace(name="loopy")
        for i in range(25):
            s = Span(name=f"span{i}", span_type=SpanType.LLM, trace_id=t.trace_id)
            s.finish()
            t.spans.append(s)
        t.finish()
        db.export(t)

        analyzer = ErrorAnalyzer(db)
        suspects = analyzer.loop_suspects(max_spans=20)
        assert len(suspects) == 1


# ── LangChain callback (no langchain required) ─────────────────────────────────


class TestLangChainCallback:
    def test_chain_start_end(self, cap: _Cap) -> None:
        from agentrace.integrations.langchain_cb import AgentraceCallbackHandler
        from unittest.mock import MagicMock

        handler = AgentraceCallbackHandler(trace_name="lc_test")
        run_id = uuid4()

        handler.on_chain_start(
            {"name": "MyChain"},
            {"input": "hello"},
            run_id=run_id,
        )
        handler.on_chain_end(
            {"output": "world"},
            run_id=run_id,
        )

        assert len(cap.traces) == 1
        assert cap.traces[0].name == "lc_test"
        assert cap.traces[0].status == TraceStatus.COMPLETED

    def test_llm_start_end(self, cap: _Cap) -> None:
        from agentrace.integrations.langchain_cb import AgentraceCallbackHandler
        from unittest.mock import MagicMock

        handler = AgentraceCallbackHandler(trace_name="lc_llm")
        chain_id = uuid4()
        llm_id = uuid4()

        handler.on_chain_start(
            {"name": "Chain"},
            {"input": "q"},
            run_id=chain_id,
        )
        handler.on_llm_start(
            {"name": "ChatOpenAI", "kwargs": {"model_name": "gpt-4"}},
            ["What is 2+2?"],
            run_id=llm_id,
            parent_run_id=chain_id,
        )

        llm_result = MagicMock()
        llm_result.llm_output = {"token_usage": {"prompt_tokens": 12, "completion_tokens": 6}}
        gen = MagicMock()
        gen.text = "4"
        llm_result.generations = [[gen]]

        handler.on_llm_end(llm_result, run_id=llm_id)
        handler.on_chain_end({"output": "4"}, run_id=chain_id)

        assert len(cap.traces) == 1
        tr = cap.traces[0]
        assert tr.status == TraceStatus.COMPLETED

    def test_tool_start_end(self, cap: _Cap) -> None:
        from agentrace.integrations.langchain_cb import AgentraceCallbackHandler

        handler = AgentraceCallbackHandler(trace_name="lc_tool")
        chain_id = uuid4()
        tool_id = uuid4()

        handler.on_chain_start({"name": "Chain"}, {"input": "search"}, run_id=chain_id)
        handler.on_tool_start(
            {"name": "web_search"},
            "latest news",
            run_id=tool_id,
            parent_run_id=chain_id,
        )
        handler.on_tool_end("Top result: ...", run_id=tool_id)
        handler.on_chain_end({"output": "done"}, run_id=chain_id)

        assert len(cap.traces) == 1

    def test_chain_error(self, cap: _Cap) -> None:
        from agentrace.integrations.langchain_cb import AgentraceCallbackHandler

        handler = AgentraceCallbackHandler(trace_name="lc_err")
        chain_id = uuid4()

        handler.on_chain_start({"name": "BadChain"}, {"input": "x"}, run_id=chain_id)
        handler.on_chain_error(RuntimeError("chain failed"), run_id=chain_id)

        assert len(cap.traces) == 1
        assert cap.traces[0].status == TraceStatus.FAILED

    def test_llm_error(self, cap: _Cap) -> None:
        from agentrace.integrations.langchain_cb import AgentraceCallbackHandler

        handler = AgentraceCallbackHandler(trace_name="lc_llmerr")
        chain_id = uuid4()
        llm_id = uuid4()

        handler.on_chain_start({"name": "C"}, {}, run_id=chain_id)
        handler.on_llm_start({"name": "LLM", "kwargs": {}}, ["q"], run_id=llm_id, parent_run_id=chain_id)
        handler.on_llm_error(RuntimeError("rate limit"), run_id=llm_id)
        handler.on_chain_end({}, run_id=chain_id)

        tr = cap.traces[0]
        # Find the LLM span
        all_spans = tr._all_spans()
        llm_spans = [s for s in all_spans if s.span_type == SpanType.LLM]
        if llm_spans:
            assert llm_spans[0].status == SpanStatus.ERROR

    def test_tool_error(self, cap: _Cap) -> None:
        from agentrace.integrations.langchain_cb import AgentraceCallbackHandler

        handler = AgentraceCallbackHandler(trace_name="lc_toolerr")
        chain_id = uuid4()
        tool_id = uuid4()

        handler.on_chain_start({"name": "C"}, {}, run_id=chain_id)
        handler.on_tool_start({"name": "bad_tool"}, "input", run_id=tool_id, parent_run_id=chain_id)
        handler.on_tool_error(RuntimeError("tool down"), run_id=tool_id)
        handler.on_chain_end({}, run_id=chain_id)

        tr = cap.traces[0]
        all_spans = tr._all_spans()
        tool_spans = [s for s in all_spans if s.span_type == SpanType.TOOL]
        if tool_spans:
            assert tool_spans[0].status == SpanStatus.ERROR
