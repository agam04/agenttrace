"""Error analyzer — error rate and pattern detection."""

from __future__ import annotations

from collections import Counter
from typing import Any


class ErrorAnalyzer:
    """Analyse error patterns across stored traces.

    Args:
        exporter: A :class:`~agentrace.exporters.sqlite_exporter.SQLiteExporter`
            instance.
    """

    def __init__(self, exporter: Any) -> None:
        self._exporter = exporter

    def error_rate(self) -> float:
        """Return the fraction of traces that failed.

        Returns:
            Value in [0, 1]; ``0.0`` if no traces exist.
        """
        stats = self._exporter.get_stats()
        return float(stats.get("error_rate", 0.0))

    def failed_traces(self, limit: int = 50) -> list[dict[str, Any]]:
        """Return recent failed traces.

        Args:
            limit: Maximum number of traces to return.

        Returns:
            List of trace dicts with ``status == "FAILED"``.
        """
        traces = self._exporter.list_traces(limit=limit * 5)
        return [t for t in traces if t.get("status") == "FAILED"][:limit]

    def top_error_types(self, n: int = 10) -> list[tuple[str, int]]:
        """Return the most common error types across all spans.

        Args:
            n: Number of top errors to return.

        Returns:
            List of ``(error_type, count)`` tuples, sorted by count descending.
        """
        spans = self._get_all_error_spans()
        counter: Counter[str] = Counter()
        for span in spans:
            et = span.get("error_type") or "Unknown"
            counter[et] += 1
        return counter.most_common(n)

    def top_error_messages(self, n: int = 10) -> list[tuple[str, int]]:
        """Return the most common error messages across all spans.

        Args:
            n: Number of top messages to return.

        Returns:
            List of ``(message, count)`` tuples, sorted by count descending.
        """
        spans = self._get_all_error_spans()
        counter: Counter[str] = Counter()
        for span in spans:
            msg = (span.get("error_message") or "")[:200]
            if msg:
                counter[msg] += 1
        return counter.most_common(n)

    def error_rate_by_trace_name(self) -> dict[str, float]:
        """Return error rates grouped by trace name.

        Returns:
            Dict mapping trace name to error fraction.
        """
        traces = self._exporter.list_traces(limit=10_000)
        buckets: dict[str, dict[str, int]] = {}
        for t in traces:
            name = t.get("name", "unknown")
            if name not in buckets:
                buckets[name] = {"total": 0, "failed": 0}
            buckets[name]["total"] += 1
            if t.get("status") == "FAILED":
                buckets[name]["failed"] += 1
        return {
            name: round(v["failed"] / v["total"], 4)
            for name, v in buckets.items()
            if v["total"] > 0
        }

    def loop_suspects(self, max_spans: int = 20) -> list[dict[str, Any]]:
        """Return traces that have an unusually high span count (potential loops).

        Args:
            max_spans: Traces with more than this many spans are flagged.

        Returns:
            List of trace dicts ordered by span count descending.
        """
        traces = self._exporter.list_traces(limit=10_000)
        suspects = []
        for t in traces:
            full = self._exporter.get_trace(t["trace_id"])
            if full and len(full.get("spans", [])) > max_spans:
                t["span_count"] = len(full["spans"])
                suspects.append(t)
        return sorted(suspects, key=lambda x: x.get("span_count", 0), reverse=True)

    def _get_all_error_spans(self) -> list[dict[str, Any]]:
        traces = self._exporter.list_traces(limit=10_000)
        spans: list[dict[str, Any]] = []
        for t in traces:
            full = self._exporter.get_trace(t["trace_id"])
            if full:
                for span in full.get("spans", []):
                    if span.get("status") == "ERROR":
                        spans.append(span)
        return spans
