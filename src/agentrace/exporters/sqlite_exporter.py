"""SQLite exporter — the default storage backend.

Traces, spans, and span events are persisted to a local SQLite database.
No external services are required.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any

from agentrace.spans import Span, SpanEvent, Trace

_CREATE_TRACES = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    start_time TIMESTAMP NOT NULL,
    end_time TIMESTAMP,
    status TEXT NOT NULL,
    input TEXT,
    output TEXT,
    metadata JSON,
    total_tokens INTEGER DEFAULT 0,
    total_cost_usd REAL DEFAULT 0.0,
    total_duration_ms REAL DEFAULT 0.0
);
"""

_CREATE_SPANS = """
CREATE TABLE IF NOT EXISTS spans (
    span_id TEXT PRIMARY KEY,
    trace_id TEXT REFERENCES traces(trace_id),
    parent_span_id TEXT,
    name TEXT NOT NULL,
    span_type TEXT NOT NULL,
    start_time TIMESTAMP NOT NULL,
    end_time TIMESTAMP,
    duration_ms REAL,
    model TEXT,
    provider TEXT,
    input_tokens INTEGER,
    output_tokens INTEGER,
    total_tokens INTEGER,
    cost_usd REAL,
    temperature REAL,
    input_data TEXT,
    output_data TEXT,
    tool_name TEXT,
    tool_args JSON,
    status TEXT DEFAULT 'OK',
    error_message TEXT,
    error_type TEXT
);
"""

_CREATE_EVENTS = """
CREATE TABLE IF NOT EXISTS span_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    span_id TEXT REFERENCES spans(span_id),
    timestamp TIMESTAMP NOT NULL,
    name TEXT NOT NULL,
    attributes JSON
);
"""

_CREATE_INDEXES = [
    "CREATE INDEX IF NOT EXISTS idx_spans_trace ON spans(trace_id);",
    "CREATE INDEX IF NOT EXISTS idx_spans_parent ON spans(parent_span_id);",
    "CREATE INDEX IF NOT EXISTS idx_events_span ON span_events(span_id);",
    "CREATE INDEX IF NOT EXISTS idx_traces_start ON traces(start_time);",
]


def _serialize(value: Any) -> str | None:
    """Convert any value to a storable string."""
    if value is None:
        return None
    if isinstance(value, str):
        return value
    try:
        return json.dumps(value, default=str)
    except (TypeError, ValueError):
        return str(value)


class SQLiteExporter:
    """Writes completed traces and their spans to a SQLite database.

    Args:
        db_path: Filesystem path for the SQLite file.
            Defaults to ``"./agentrace.db"``.
    """

    def __init__(self, db_path: str = "./agentrace.db") -> None:
        self.db_path = Path(db_path)
        self._lock = Lock()
        self._conn: sqlite3.Connection | None = None
        self._init_db()

    def _init_db(self) -> None:
        """Create tables if they don't already exist."""
        with self._get_conn() as conn:
            conn.execute(_CREATE_TRACES)
            conn.execute(_CREATE_SPANS)
            conn.execute(_CREATE_EVENTS)
            for idx in _CREATE_INDEXES:
                conn.execute(idx)

    @contextmanager
    def _get_conn(self) -> Generator[sqlite3.Connection, None, None]:
        """Thread-safe context-managed connection."""
        with self._lock:
            conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
            conn.row_factory = sqlite3.Row
            try:
                yield conn
                conn.commit()
            except Exception:
                conn.rollback()
                raise
            finally:
                conn.close()

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def export(self, trace: Trace) -> None:
        """Persist a completed trace and all its spans.

        Args:
            trace: The finished :class:`~agentrace.spans.Trace` to store.
        """
        with self._get_conn() as conn:
            self._upsert_trace(conn, trace)
            for span in trace._all_spans():
                self._upsert_span(conn, span)
                for event in span.events:
                    self._insert_event(conn, span.span_id, event)

    def _upsert_trace(self, conn: sqlite3.Connection, trace: Trace) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO traces
                (trace_id, name, start_time, end_time, status, input, output,
                 metadata, total_tokens, total_cost_usd, total_duration_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                trace.trace_id,
                trace.name,
                trace.start_time.isoformat(),
                trace.end_time.isoformat() if trace.end_time else None,
                trace.status.value,
                trace.input,
                trace.output,
                json.dumps(trace.metadata),
                trace.total_tokens,
                trace.total_cost_usd,
                trace.total_duration_ms,
            ),
        )

    def _upsert_span(self, conn: sqlite3.Connection, span: Span) -> None:
        conn.execute(
            """
            INSERT OR REPLACE INTO spans
                (span_id, trace_id, parent_span_id, name, span_type,
                 start_time, end_time, duration_ms, model, provider,
                 input_tokens, output_tokens, total_tokens, cost_usd, temperature,
                 input_data, output_data, tool_name, tool_args,
                 status, error_message, error_type)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                span.span_id,
                span.trace_id,
                span.parent_span_id,
                span.name,
                span.span_type.value,
                span.start_time.isoformat(),
                span.end_time.isoformat() if span.end_time else None,
                span.duration_ms,
                span.model,
                span.provider,
                span.input_tokens,
                span.output_tokens,
                span.total_tokens,
                span.cost_usd,
                span.temperature,
                _serialize(span.input_data),
                _serialize(span.output_data),
                span.tool_name,
                json.dumps(span.tool_args) if span.tool_args else None,
                span.status.value,
                span.error_message,
                span.error_type,
            ),
        )

    def _insert_event(
        self, conn: sqlite3.Connection, span_id: str, event: SpanEvent
    ) -> None:
        conn.execute(
            """
            INSERT INTO span_events (span_id, timestamp, name, attributes)
            VALUES (?, ?, ?, ?)
            """,
            (
                span_id,
                event.timestamp.isoformat(),
                event.name,
                json.dumps(event.attributes),
            ),
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_trace(self, trace_id: str) -> dict[str, Any] | None:
        """Retrieve a single trace row plus all its spans.

        Args:
            trace_id: The UUID of the trace.

        Returns:
            A dict representation or ``None`` if not found.
        """
        with self._get_conn() as conn:
            row = conn.execute(
                "SELECT * FROM traces WHERE trace_id = ?", (trace_id,)
            ).fetchone()
            if row is None:
                return None
            trace_dict = dict(row)
            trace_dict["spans"] = self._get_spans_for_trace(conn, trace_id)
            return trace_dict

    def list_traces(self, limit: int = 50, offset: int = 0) -> list[dict[str, Any]]:
        """Return recent traces ordered by start time descending.

        Args:
            limit: Maximum number of traces to return.
            offset: Number of traces to skip.

        Returns:
            List of trace dicts (without span details).
        """
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT * FROM traces
                ORDER BY start_time DESC
                LIMIT ? OFFSET ?
                """,
                (limit, offset),
            ).fetchall()
            return [dict(r) for r in rows]

    def count_traces(self) -> int:
        """Return the total number of stored traces."""
        with self._get_conn() as conn:
            row = conn.execute("SELECT COUNT(*) FROM traces").fetchone()
            return row[0] if row else 0

    def _get_spans_for_trace(
        self, conn: sqlite3.Connection, trace_id: str
    ) -> list[dict[str, Any]]:
        rows = conn.execute(
            "SELECT * FROM spans WHERE trace_id = ? ORDER BY start_time",
            (trace_id,),
        ).fetchall()
        spans = []
        for row in rows:
            span_dict = dict(row)
            span_dict["events"] = self._get_events_for_span(conn, row["span_id"])
            spans.append(span_dict)
        return spans

    def _get_events_for_span(
        self, conn: sqlite3.Connection, span_id: str
    ) -> list[dict[str, Any]]:
        rows = conn.execute(
            "SELECT * FROM span_events WHERE span_id = ? ORDER BY timestamp",
            (span_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_stats(self) -> dict[str, Any]:
        """Return aggregate statistics across all traces.

        Returns:
            Dict with keys: ``total_traces``, ``completed``, ``failed``,
            ``avg_duration_ms``, ``total_cost_usd``, ``error_rate``.
        """
        with self._get_conn() as conn:
            row = conn.execute(
                """
                SELECT
                    COUNT(*) AS total_traces,
                    SUM(CASE WHEN status = 'COMPLETED' THEN 1 ELSE 0 END) AS completed,
                    SUM(CASE WHEN status = 'FAILED' THEN 1 ELSE 0 END) AS failed,
                    AVG(total_duration_ms) AS avg_duration_ms,
                    SUM(total_cost_usd) AS total_cost_usd,
                    SUM(total_tokens) AS total_tokens
                FROM traces
                """
            ).fetchone()
            if row is None:
                return {}
            result = dict(row)
            total = result.get("total_traces") or 0
            failed = result.get("failed") or 0
            result["error_rate"] = round(failed / total, 4) if total > 0 else 0.0
            return result

    def delete_trace(self, trace_id: str) -> bool:
        """Delete a trace and all associated data.

        Args:
            trace_id: The UUID of the trace to delete.

        Returns:
            ``True`` if a trace was deleted, ``False`` if not found.
        """
        with self._get_conn() as conn:
            # Cascade: delete events → spans → trace
            span_ids = [
                r[0]
                for r in conn.execute(
                    "SELECT span_id FROM spans WHERE trace_id = ?", (trace_id,)
                ).fetchall()
            ]
            for sid in span_ids:
                conn.execute("DELETE FROM span_events WHERE span_id = ?", (sid,))
            conn.execute("DELETE FROM spans WHERE trace_id = ?", (trace_id,))
            cur = conn.execute("DELETE FROM traces WHERE trace_id = ?", (trace_id,))
            return cur.rowcount > 0

    def get_cost_by_model(self) -> list[dict[str, Any]]:
        """Return cost aggregated per model name.

        Returns:
            List of dicts with ``model``, ``total_cost_usd``, ``total_tokens``.
        """
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT model,
                       SUM(cost_usd) AS total_cost_usd,
                       SUM(total_tokens) AS total_tokens,
                       COUNT(*) AS span_count
                FROM spans
                WHERE model IS NOT NULL
                GROUP BY model
                ORDER BY total_cost_usd DESC
                """
            ).fetchall()
            return [dict(r) for r in rows]

    def get_latency_percentiles(self) -> dict[str, float]:
        """Return P50 / P95 / P99 latency for completed traces (ms).

        Returns:
            Dict with keys ``p50``, ``p95``, ``p99``.
        """
        with self._get_conn() as conn:
            rows = conn.execute(
                """
                SELECT total_duration_ms FROM traces
                WHERE status = 'COMPLETED' AND total_duration_ms IS NOT NULL
                ORDER BY total_duration_ms
                """
            ).fetchall()
            values = [r[0] for r in rows]
            if not values:
                return {"p50": 0.0, "p95": 0.0, "p99": 0.0}

            def _pct(data: list[float], p: float) -> float:
                idx = max(0, int(len(data) * p / 100) - 1)
                return round(data[idx], 2)

            return {
                "p50": _pct(values, 50),
                "p95": _pct(values, 95),
                "p99": _pct(values, 99),
            }
