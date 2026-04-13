"""Latency analyzer — P50/P95/P99 latency breakdowns."""

from __future__ import annotations

from typing import Any


class LatencyAnalyzer:
    """Analyse latency data from an SQLite exporter.

    Args:
        exporter: A :class:`~agentrace.exporters.sqlite_exporter.SQLiteExporter`
            instance.
    """

    def __init__(self, exporter: Any) -> None:
        self._exporter = exporter

    def percentiles(self) -> dict[str, float]:
        """Return P50, P95, P99 latency for completed traces (ms).

        Returns:
            Dict with keys ``p50``, ``p95``, ``p99``.
        """
        return dict(self._exporter.get_latency_percentiles())

    def slowest_traces(self, n: int = 10) -> list[dict[str, Any]]:
        """Return the *n* slowest completed traces.

        Args:
            n: Number of traces to return.

        Returns:
            List of trace dicts ordered by ``total_duration_ms`` descending.
        """
        traces = self._exporter.list_traces(limit=1000)
        completed = [t for t in traces if t.get("status") == "COMPLETED"]
        return sorted(completed, key=lambda t: t.get("total_duration_ms") or 0, reverse=True)[:n]

    def slowest_spans(self, n: int = 10) -> list[dict[str, Any]]:
        """Return the *n* slowest spans across all stored traces.

        Args:
            n: Number of spans to return.

        Returns:
            List of span dicts ordered by ``duration_ms`` descending.
        """
        spans = self._get_all_spans()
        return sorted(spans, key=lambda s: s.get("duration_ms") or 0, reverse=True)[:n]

    def average_by_span_type(self) -> dict[str, float]:
        """Return average duration (ms) grouped by span type.

        Returns:
            Dict mapping span type string to average ``duration_ms``.
        """
        spans = self._get_all_spans()
        buckets: dict[str, list[float]] = {}
        for span in spans:
            st = span.get("span_type", "UNKNOWN")
            ms = span.get("duration_ms") or 0.0
            buckets.setdefault(st, []).append(ms)
        return {k: round(sum(v) / len(v), 2) for k, v in buckets.items()}

    def _get_all_spans(self) -> list[dict[str, Any]]:
        """Fetch every span from the database."""
        traces = self._exporter.list_traces(limit=10_000)
        spans: list[dict[str, Any]] = []
        for t in traces:
            full = self._exporter.get_trace(t["trace_id"])
            if full:
                spans.extend(full.get("spans", []))
        return spans

    @staticmethod
    def percentile(values: list[float], p: float) -> float:
        """Compute the *p*-th percentile of *values*.

        Args:
            values: List of numeric values.
            p: Percentile in the range [0, 100].

        Returns:
            Percentile value, or ``0.0`` for an empty list.
        """
        if not values:
            return 0.0
        sorted_values = sorted(values)
        idx = max(0, int(len(sorted_values) * p / 100) - 1)
        return sorted_values[idx]
