"""Tests for all three exporters."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from agentrace.exporters.console_exporter import ConsoleExporter
from agentrace.exporters.json_exporter import JsonExporter
from agentrace.exporters.sqlite_exporter import SQLiteExporter
from agentrace.spans import Span, SpanType, Trace, TraceStatus


class TestSQLiteExporter:
    def test_write_and_read_trace(self, tmp_db: SQLiteExporter, sample_trace: Trace) -> None:
        tmp_db.export(sample_trace)
        retrieved = tmp_db.get_trace(sample_trace.trace_id)
        assert retrieved is not None
        assert retrieved["trace_id"] == sample_trace.trace_id
        assert retrieved["name"] == "test_agent"
        assert len(retrieved["spans"]) == 2

    def test_list_traces(self, tmp_db: SQLiteExporter, sample_trace: Trace) -> None:
        tmp_db.export(sample_trace)
        traces = tmp_db.list_traces(limit=10)
        assert len(traces) == 1
        assert traces[0]["name"] == "test_agent"

    def test_count_traces(self, tmp_db: SQLiteExporter, sample_trace: Trace) -> None:
        assert tmp_db.count_traces() == 0
        tmp_db.export(sample_trace)
        assert tmp_db.count_traces() == 1

    def test_delete_trace(self, tmp_db: SQLiteExporter, sample_trace: Trace) -> None:
        tmp_db.export(sample_trace)
        deleted = tmp_db.delete_trace(sample_trace.trace_id)
        assert deleted is True
        assert tmp_db.get_trace(sample_trace.trace_id) is None

    def test_delete_nonexistent(self, tmp_db: SQLiteExporter) -> None:
        assert tmp_db.delete_trace("nonexistent") is False

    def test_stats(self, tmp_db: SQLiteExporter, sample_trace: Trace) -> None:
        tmp_db.export(sample_trace)
        stats = tmp_db.get_stats()
        assert stats["total_traces"] == 1
        assert stats["completed"] == 1
        assert stats["failed"] == 0
        assert stats["error_rate"] == 0.0

    def test_cost_by_model(self, tmp_db: SQLiteExporter, sample_trace: Trace) -> None:
        tmp_db.export(sample_trace)
        cost = tmp_db.get_cost_by_model()
        assert len(cost) > 0
        gpt4 = next((r for r in cost if r["model"] == "gpt-4"), None)
        assert gpt4 is not None

    def test_latency_percentiles(self, tmp_db: SQLiteExporter, sample_trace: Trace) -> None:
        tmp_db.export(sample_trace)
        pcts = tmp_db.get_latency_percentiles()
        assert "p50" in pcts
        assert "p95" in pcts
        assert "p99" in pcts

    def test_upsert_idempotent(self, tmp_db: SQLiteExporter, sample_trace: Trace) -> None:
        tmp_db.export(sample_trace)
        tmp_db.export(sample_trace)  # second export should upsert
        assert tmp_db.count_traces() == 1

    def test_pagination(self, tmp_db: SQLiteExporter) -> None:
        for i in range(5):
            t = Trace(name=f"trace-{i}")
            t.finish()
            tmp_db.export(t)
        page1 = tmp_db.list_traces(limit=3, offset=0)
        page2 = tmp_db.list_traces(limit=3, offset=3)
        assert len(page1) == 3
        assert len(page2) == 2


class TestJsonExporter:
    def test_writes_jsonl(self, tmp_path: Path, sample_trace: Trace) -> None:
        path = str(tmp_path / "traces.jsonl")
        exporter = JsonExporter(json_path=path)
        exporter.export(sample_trace)

        lines = Path(path).read_text().strip().splitlines()
        assert len(lines) == 1
        data = json.loads(lines[0])
        assert data["trace_id"] == sample_trace.trace_id
        assert data["name"] == "test_agent"

    def test_appends_multiple(self, tmp_path: Path, sample_trace: Trace) -> None:
        path = str(tmp_path / "traces.jsonl")
        exporter = JsonExporter(json_path=path)
        exporter.export(sample_trace)
        exporter.export(sample_trace)

        lines = Path(path).read_text().strip().splitlines()
        assert len(lines) == 2


class TestConsoleExporter:
    def test_renders_without_error(self, sample_trace: Trace) -> None:
        from rich.console import Console
        buf = io.StringIO()
        console = Console(file=buf, no_color=True, width=120)
        exporter = ConsoleExporter(console=console)
        exporter.export(sample_trace)

        output = buf.getvalue()
        assert "test_agent" in output
        assert "gpt-4" in output
