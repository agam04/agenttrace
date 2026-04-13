"""Tests for cost, latency, and error analyzers."""

from __future__ import annotations

import pytest

from agentrace.analyzers.cost_analyzer import CostAnalyzer, calculate_cost
from agentrace.analyzers.error_analyzer import ErrorAnalyzer
from agentrace.analyzers.latency_analyzer import LatencyAnalyzer
from agentrace.exporters.sqlite_exporter import SQLiteExporter
from agentrace.spans import Span, SpanType, Trace, TraceStatus


def _make_trace(name: str, status: TraceStatus = TraceStatus.COMPLETED) -> Trace:
    t = Trace(name=name)
    t.finish(status)
    return t


class TestCostAnalyzer:
    def test_known_model(self) -> None:
        cost = calculate_cost("gpt-4", 1000, 1000)
        assert cost is not None
        assert cost == pytest.approx(0.03 + 0.06)

    def test_gpt4o_mini(self) -> None:
        cost = calculate_cost("gpt-4o-mini", 1000, 1000)
        assert cost is not None
        assert cost > 0

    def test_unknown_model(self) -> None:
        cost = calculate_cost("unknown-model-xyz", 100, 50)
        assert cost is None

    def test_claude_haiku(self) -> None:
        cost = calculate_cost("claude-haiku-4-5", 1000, 1000)
        assert cost is not None

    def test_prefix_match(self) -> None:
        # Should match "gpt-4o" prefix
        cost = calculate_cost("gpt-4o-2024-11-20", 1000, 500)
        assert cost is not None

    def test_update_pricing(self) -> None:
        CostAnalyzer.update_pricing("test-model-99", 0.01, 0.02)
        cost = calculate_cost("test-model-99", 1000, 1000)
        assert cost == pytest.approx(0.01 + 0.02)

    def test_total_cost(self, tmp_db: SQLiteExporter) -> None:
        from agentrace.spans import Span, SpanStatus
        trace = Trace(name="test")
        span = Span(name="llm", span_type=SpanType.LLM, trace_id=trace.trace_id)
        span.set_tokens(100, 50)
        span.cost_usd = 0.01
        span.finish()
        trace.spans = [span]
        trace.finish()
        tmp_db.export(trace)

        analyzer = CostAnalyzer(tmp_db)
        assert analyzer.total_cost() == pytest.approx(0.01)


class TestLatencyAnalyzer:
    def test_percentile_static(self) -> None:
        values = list(range(1, 101))  # 1–100
        assert LatencyAnalyzer.percentile(values, 50) == 50
        assert LatencyAnalyzer.percentile(values, 95) == 95
        assert LatencyAnalyzer.percentile(values, 99) == 99

    def test_percentile_empty(self) -> None:
        assert LatencyAnalyzer.percentile([], 50) == 0.0

    def test_slowest_traces(self, tmp_db: SQLiteExporter) -> None:
        for i in range(5):
            t = Trace(name=f"t{i}")
            t.finish()
            # Manually set duration
            t.total_duration_ms = float(i * 100)
            tmp_db.export(t)

        analyzer = LatencyAnalyzer(tmp_db)
        slowest = analyzer.slowest_traces(n=3)
        assert len(slowest) == 3
        # Should be ordered slowest first
        durs = [s.get("total_duration_ms", 0) for s in slowest]
        assert durs == sorted(durs, reverse=True)


class TestErrorAnalyzer:
    def test_error_rate_zero(self, tmp_db: SQLiteExporter) -> None:
        for i in range(3):
            t = _make_trace(f"t{i}", TraceStatus.COMPLETED)
            tmp_db.export(t)
        analyzer = ErrorAnalyzer(tmp_db)
        assert analyzer.error_rate() == 0.0

    def test_error_rate_partial(self, tmp_db: SQLiteExporter) -> None:
        tmp_db.export(_make_trace("ok1"))
        tmp_db.export(_make_trace("ok2"))
        tmp_db.export(_make_trace("fail1", TraceStatus.FAILED))
        tmp_db.export(_make_trace("fail2", TraceStatus.FAILED))

        analyzer = ErrorAnalyzer(tmp_db)
        assert analyzer.error_rate() == pytest.approx(0.5)

    def test_failed_traces(self, tmp_db: SQLiteExporter) -> None:
        tmp_db.export(_make_trace("ok"))
        tmp_db.export(_make_trace("bad", TraceStatus.FAILED))

        analyzer = ErrorAnalyzer(tmp_db)
        failed = analyzer.failed_traces()
        assert len(failed) == 1
        assert failed[0]["name"] == "bad"

    def test_error_rate_by_name(self, tmp_db: SQLiteExporter) -> None:
        for i in range(3):
            tmp_db.export(_make_trace("agent_a"))
        tmp_db.export(_make_trace("agent_a", TraceStatus.FAILED))
        tmp_db.export(_make_trace("agent_b", TraceStatus.FAILED))

        analyzer = ErrorAnalyzer(tmp_db)
        rates = analyzer.error_rate_by_trace_name()
        assert "agent_a" in rates
        assert rates["agent_a"] == pytest.approx(0.25)
        assert rates["agent_b"] == pytest.approx(1.0)
