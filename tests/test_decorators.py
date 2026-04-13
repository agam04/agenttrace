"""Tests for the @trace decorator."""

from __future__ import annotations

import asyncio

import pytest

from agentrace._global import _tracer
from agentrace.decorators import trace
from agentrace.spans import TraceStatus


class _CapturingExporter:
    def __init__(self) -> None:
        self.traces: list = []

    def export(self, t: object) -> None:
        self.traces.append(t)


@pytest.fixture(autouse=True)
def fresh_exporter() -> _CapturingExporter:
    exp = _CapturingExporter()
    _tracer.set_exporter(exp)
    yield exp
    _tracer.set_exporter(None)  # type: ignore[arg-type]


class TestTraceDecorator:
    def test_sync_function(self, fresh_exporter: _CapturingExporter) -> None:
        @trace(name="my_func")
        def add(a: int, b: int) -> int:
            return a + b

        result = add(1, 2)
        assert result == 3
        assert len(fresh_exporter.traces) == 1
        tr = fresh_exporter.traces[0]
        assert tr.name == "my_func"
        assert tr.status == TraceStatus.COMPLETED

    def test_sync_exception(self, fresh_exporter: _CapturingExporter) -> None:
        @trace
        def boom() -> None:
            raise RuntimeError("oops")

        with pytest.raises(RuntimeError):
            boom()

        assert len(fresh_exporter.traces) == 1
        assert fresh_exporter.traces[0].status == TraceStatus.FAILED

    @pytest.mark.asyncio
    async def test_async_function(self, fresh_exporter: _CapturingExporter) -> None:
        @trace(name="async_greet")
        async def greet(name: str) -> str:
            await asyncio.sleep(0.001)
            return f"Hello, {name}!"

        result = await greet("World")
        assert result == "Hello, World!"
        assert len(fresh_exporter.traces) == 1
        assert fresh_exporter.traces[0].name == "async_greet"

    @pytest.mark.asyncio
    async def test_async_exception(self, fresh_exporter: _CapturingExporter) -> None:
        @trace
        async def fail() -> None:
            raise ValueError("async boom")

        with pytest.raises(ValueError):
            await fail()

        assert fresh_exporter.traces[0].status == TraceStatus.FAILED

    def test_no_parentheses(self, fresh_exporter: _CapturingExporter) -> None:
        @trace
        def simple() -> str:
            return "ok"

        simple()
        assert len(fresh_exporter.traces) == 1

    def test_captures_args(self, fresh_exporter: _CapturingExporter) -> None:
        @trace(name="fn", capture_args=True)
        def fn(x: int) -> int:
            return x * 2

        fn(42)
        tr = fresh_exporter.traces[0]
        assert tr.input != ""
        assert "42" in tr.input

    def test_preserves_return_value(self, fresh_exporter: _CapturingExporter) -> None:
        @trace
        def compute() -> dict:
            return {"answer": 42}

        result = compute()
        assert result == {"answer": 42}
