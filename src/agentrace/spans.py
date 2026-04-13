"""Span data model — the core building block of a trace."""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from enum import StrEnum
from typing import Any


class SpanType(StrEnum):
    """Classifies what a span represents."""

    LLM = "LLM"
    TOOL = "TOOL"
    RETRIEVAL = "RETRIEVAL"
    CHAIN = "CHAIN"
    CUSTOM = "CUSTOM"


class SpanStatus(StrEnum):
    """Outcome of a span."""

    OK = "OK"
    ERROR = "ERROR"
    RUNNING = "RUNNING"


class TraceStatus(StrEnum):
    """Outcome of a top-level trace."""

    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


@dataclass
class SpanEvent:
    """A timestamped log entry within a span.

    Args:
        name: Short label for the event (e.g. ``"prompt_sent"``).
        attributes: Arbitrary key-value pairs attached to the event.
        timestamp: When the event occurred; defaults to *now* (UTC).
    """

    name: str
    attributes: dict[str, Any] = field(default_factory=dict)
    timestamp: datetime = field(default_factory=lambda: datetime.now(UTC))


@dataclass
class Span:
    """A single step within a :class:`Trace`.

    Spans may nest arbitrarily deep via :attr:`parent_span_id` /
    :attr:`children`.  Use the context-manager interface on the live span
    object returned by :meth:`Tracer.span` rather than constructing spans
    directly.

    Args:
        name: Human-readable label (e.g. ``"llm_call"``, ``"tool:search_db"``).
        span_type: What kind of operation this span covers.
        trace_id: ID of the owning :class:`Trace`.
        parent_span_id: ID of the enclosing span, if any.
    """

    name: str
    span_type: SpanType
    trace_id: str
    parent_span_id: str | None = None

    span_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    start_time: datetime = field(default_factory=lambda: datetime.now(UTC))
    end_time: datetime | None = None
    duration_ms: float = 0.0

    # LLM-specific
    model: str | None = None
    provider: str | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    total_tokens: int | None = None
    cost_usd: float | None = None
    temperature: float | None = None

    # Content
    input_data: Any = None
    output_data: Any = None

    # Tool-specific
    tool_name: str | None = None
    tool_args: dict[str, Any] | None = None

    # Status
    status: SpanStatus = SpanStatus.RUNNING
    error_message: str | None = None
    error_type: str | None = None

    children: list[Span] = field(default_factory=list)
    events: list[SpanEvent] = field(default_factory=list)

    # ------------------------------------------------------------------ #
    # Mutation helpers                                                     #
    # ------------------------------------------------------------------ #

    def set_output(self, output: Any) -> None:
        """Record the output produced by this span."""
        self.output_data = output

    def set_tokens(
        self,
        input: int = 0,  # noqa: A002
        output: int = 0,
        total: int | None = None,
    ) -> None:
        """Record token usage for an LLM span.

        Args:
            input: Number of prompt / input tokens.
            output: Number of completion / output tokens.
            total: Total tokens; computed as ``input + output`` when omitted.
        """
        self.input_tokens = input
        self.output_tokens = output
        self.total_tokens = total if total is not None else input + output

    def add_event(self, name: str, **attributes: Any) -> SpanEvent:
        """Append a timestamped event to this span.

        Args:
            name: Short event label.
            **attributes: Arbitrary event metadata.

        Returns:
            The newly created :class:`SpanEvent`.
        """
        event = SpanEvent(name=name, attributes=dict(attributes))
        self.events.append(event)
        return event

    def finish(self, status: SpanStatus = SpanStatus.OK) -> None:
        """Close the span and compute :attr:`duration_ms`.

        Args:
            status: Final status; defaults to :attr:`SpanStatus.OK`.
        """
        self.end_time = datetime.now(UTC)
        self.status = status
        self.duration_ms = (
            (self.end_time - self.start_time).total_seconds() * 1000
        )

    def finish_error(self, error: BaseException) -> None:
        """Close the span in an error state.

        Args:
            error: The exception that caused the failure.
        """
        self.error_message = str(error)
        self.error_type = type(error).__name__
        self.finish(status=SpanStatus.ERROR)


@dataclass
class Trace:
    """A complete agent execution from user input to final output.

    Args:
        name: Logical name for this trace (e.g. ``"customer_support_agent"``).
        input: The raw user query / trigger that started the trace.
        metadata: Optional arbitrary metadata dict.
    """

    name: str
    input: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    trace_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    start_time: datetime = field(default_factory=lambda: datetime.now(UTC))
    end_time: datetime | None = None
    status: TraceStatus = TraceStatus.RUNNING
    output: str | None = None
    spans: list[Span] = field(default_factory=list)

    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_duration_ms: float = 0.0

    def set_output(self, output: str) -> None:
        """Record the final agent output for this trace.

        Args:
            output: Final response string.
        """
        self.output = output

    def finish(self, status: TraceStatus = TraceStatus.COMPLETED) -> None:
        """Close the trace, compute totals, and set end time.

        Args:
            status: Final status; defaults to :attr:`TraceStatus.COMPLETED`.
        """
        self.end_time = datetime.now(UTC)
        self.status = status
        self.total_duration_ms = (
            (self.end_time - self.start_time).total_seconds() * 1000
        )
        self._aggregate_totals()

    def _aggregate_totals(self) -> None:
        """Recompute token and cost totals from all spans."""
        self.total_tokens = 0
        self.total_cost_usd = 0.0
        for span in self._all_spans():
            self.total_tokens += span.total_tokens or 0
            self.total_cost_usd += span.cost_usd or 0.0

    def _all_spans(self) -> list[Span]:
        """Return a flat list of every span in the tree."""
        result: list[Span] = []

        def _walk(spans: list[Span]) -> None:
            for s in spans:
                result.append(s)
                _walk(s.children)

        _walk(self.spans)
        return result
