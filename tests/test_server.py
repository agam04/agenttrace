"""Tests for the FastAPI trace viewer backend."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from agentrace.exporters.sqlite_exporter import SQLiteExporter
from agentrace.server.app import create_app
from agentrace.spans import Span, SpanType, Trace, TraceStatus


@pytest.fixture()
def db_path(tmp_path: Path) -> str:
    return str(tmp_path / "test.db")


@pytest.fixture()
def client(db_path: str) -> TestClient:
    app = create_app(db_path=db_path)
    return TestClient(app)


@pytest.fixture()
def db(db_path: str) -> SQLiteExporter:
    return SQLiteExporter(db_path=db_path)


@pytest.fixture()
def stored_trace(db: SQLiteExporter) -> Trace:
    trace = Trace(name="test_agent", input="hello")
    span = Span(
        name="llm:gpt-4",
        span_type=SpanType.LLM,
        trace_id=trace.trace_id,
        model="gpt-4",
    )
    span.set_tokens(100, 50)
    span.cost_usd = 0.009
    span.finish()
    trace.spans = [span]
    trace.finish(TraceStatus.COMPLETED)
    db.export(trace)
    return trace


class TestListTraces:
    def test_empty(self, client: TestClient) -> None:
        r = client.get("/api/traces")
        assert r.status_code == 200
        data = r.json()
        assert data["total"] == 0
        assert data["traces"] == []

    def test_returns_traces(self, client: TestClient, stored_trace: Trace) -> None:
        r = client.get("/api/traces")
        assert r.status_code == 200
        data = r.json()
        assert data["total"] == 1
        assert data["traces"][0]["name"] == "test_agent"

    def test_pagination(self, client: TestClient, db: SQLiteExporter) -> None:
        for i in range(5):
            t = Trace(name=f"t{i}")
            t.finish()
            db.export(t)

        r1 = client.get("/api/traces?limit=3&offset=0")
        r2 = client.get("/api/traces?limit=3&offset=3")
        assert len(r1.json()["traces"]) == 3
        assert len(r2.json()["traces"]) == 2


class TestGetTrace:
    def test_found(self, client: TestClient, stored_trace: Trace) -> None:
        r = client.get(f"/api/traces/{stored_trace.trace_id}")
        assert r.status_code == 200
        data = r.json()
        assert data["trace_id"] == stored_trace.trace_id
        assert len(data["spans"]) == 1

    def test_not_found(self, client: TestClient) -> None:
        r = client.get("/api/traces/nonexistent-id")
        assert r.status_code == 404


class TestGetTraceTree:
    def test_tree_structure(self, client: TestClient, db: SQLiteExporter) -> None:
        trace = Trace(name="tree_test")
        parent = Span(name="chain", span_type=SpanType.CHAIN, trace_id=trace.trace_id)
        child = Span(
            name="llm",
            span_type=SpanType.LLM,
            trace_id=trace.trace_id,
            parent_span_id=parent.span_id,
        )
        child.finish()
        parent.children = [child]
        parent.finish()
        trace.spans = [parent, child]  # flat list in DB
        trace.finish()
        db.export(trace)

        r = client.get(f"/api/traces/{trace.trace_id}/tree")
        assert r.status_code == 200
        data = r.json()
        assert data["trace_id"] == trace.trace_id
        tree = data["tree"]
        assert len(tree) == 1  # one root
        assert len(tree[0]["children"]) == 1  # one child


class TestStats:
    def test_stats_empty(self, client: TestClient) -> None:
        r = client.get("/api/stats")
        assert r.status_code == 200

    def test_stats_with_data(self, client: TestClient, stored_trace: Trace) -> None:
        r = client.get("/api/stats")
        assert r.status_code == 200
        data = r.json()
        assert data["total_traces"] == 1
        assert data["completed"] == 1
        assert data["error_rate"] == 0.0

    def test_cost_stats(self, client: TestClient, stored_trace: Trace) -> None:
        r = client.get("/api/stats/cost")
        assert r.status_code == 200
        data = r.json()
        assert isinstance(data, list)
        assert any(item["model"] == "gpt-4" for item in data)

    def test_latency_stats(self, client: TestClient, stored_trace: Trace) -> None:
        r = client.get("/api/stats/latency")
        assert r.status_code == 200
        data = r.json()
        assert "p50" in data
        assert "p95" in data
        assert "p99" in data


class TestDeleteTrace:
    def test_delete_existing(self, client: TestClient, stored_trace: Trace) -> None:
        r = client.delete(f"/api/traces/{stored_trace.trace_id}")
        assert r.status_code == 200
        assert r.json()["status"] == "deleted"

        # Verify gone
        r2 = client.get(f"/api/traces/{stored_trace.trace_id}")
        assert r2.status_code == 404

    def test_delete_nonexistent(self, client: TestClient) -> None:
        r = client.delete("/api/traces/does-not-exist")
        assert r.status_code == 404


class TestIndexPage:
    def test_html_served(self, client: TestClient) -> None:
        r = client.get("/")
        assert r.status_code == 200
        assert "agentrace" in r.text.lower()
        assert "<html" in r.text.lower()
