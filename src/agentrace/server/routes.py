"""FastAPI route handlers for the trace viewer API."""

from __future__ import annotations

from typing import Any

from fastapi import APIRouter, HTTPException, Query

from agentrace.exporters.sqlite_exporter import SQLiteExporter

router = APIRouter(prefix="/api")


# Exporter is shared on app.state — set once in create_app()
def get_exporter_dep(request: Any) -> SQLiteExporter:
    return request.app.state.exporter  # type: ignore[no-any-return]


@router.get("/traces")
def list_traces(
    limit: int = Query(50, ge=1, le=500),
    offset: int = Query(0, ge=0),
    request: Any = None,
) -> dict[str, Any]:
    """List recent traces (paginated).

    Args:
        limit: Maximum number of traces to return.
        offset: Number of traces to skip.

    Returns:
        Dict with ``traces`` list and ``total`` count.
    """
    exporter = get_exporter_dep(request)
    traces = exporter.list_traces(limit=limit, offset=offset)
    total = exporter.count_traces()
    return {"traces": traces, "total": total, "limit": limit, "offset": offset}


@router.get("/traces/{trace_id}")
def get_trace(trace_id: str, request: Any = None) -> dict[str, Any]:
    """Get a single trace with all its spans.

    Args:
        trace_id: UUID of the trace.

    Returns:
        Full trace dict including ``spans``.

    Raises:
        HTTPException: 404 if the trace is not found.
    """
    exporter = get_exporter_dep(request)
    trace = exporter.get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace {trace_id!r} not found")
    return trace


@router.get("/traces/{trace_id}/tree")
def get_trace_tree(trace_id: str, request: Any = None) -> dict[str, Any]:
    """Get the hierarchical span tree for a trace.

    Args:
        trace_id: UUID of the trace.

    Returns:
        Dict with ``trace_id`` and ``tree`` (nested span structure).
    """
    exporter = get_exporter_dep(request)
    trace = exporter.get_trace(trace_id)
    if trace is None:
        raise HTTPException(status_code=404, detail=f"Trace {trace_id!r} not found")
    spans = trace.get("spans", [])
    tree = _build_tree(spans)
    return {"trace_id": trace_id, "tree": tree}


@router.get("/stats")
def get_stats(request: Any = None) -> dict[str, Any]:
    """Return aggregate statistics across all traces.

    Returns:
        Dict with ``total_traces``, ``completed``, ``failed``,
        ``avg_duration_ms``, ``total_cost_usd``, ``error_rate``.
    """
    exporter = get_exporter_dep(request)
    return exporter.get_stats()


@router.get("/stats/cost")
def get_cost_stats(request: Any = None) -> list[dict[str, Any]]:
    """Return cost breakdown by model.

    Returns:
        List of ``{model, total_cost_usd, total_tokens, span_count}``.
    """
    exporter = get_exporter_dep(request)
    return exporter.get_cost_by_model()


@router.get("/stats/latency")
def get_latency_stats(request: Any = None) -> dict[str, Any]:
    """Return P50/P95/P99 latency for completed traces (ms).

    Returns:
        Dict with ``p50``, ``p95``, ``p99``.
    """
    exporter = get_exporter_dep(request)
    return exporter.get_latency_percentiles()


@router.delete("/traces/{trace_id}")
def delete_trace(trace_id: str, request: Any = None) -> dict[str, str]:
    """Delete a trace and all its associated data.

    Args:
        trace_id: UUID of the trace to delete.

    Returns:
        Confirmation dict.

    Raises:
        HTTPException: 404 if the trace is not found.
    """
    exporter = get_exporter_dep(request)
    deleted = exporter.delete_trace(trace_id)
    if not deleted:
        raise HTTPException(status_code=404, detail=f"Trace {trace_id!r} not found")
    return {"status": "deleted", "trace_id": trace_id}


def _build_tree(spans: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert a flat span list into a nested tree structure."""
    by_id: dict[str, dict[str, Any]] = {}
    for s in spans:
        s = dict(s)
        s["children"] = []
        by_id[s["span_id"]] = s

    roots: list[dict[str, Any]] = []
    for s in by_id.values():
        parent_id = s.get("parent_span_id")
        if parent_id and parent_id in by_id:
            by_id[parent_id]["children"].append(s)
        else:
            roots.append(s)
    return roots
