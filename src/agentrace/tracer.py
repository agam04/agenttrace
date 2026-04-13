"""Core tracing engine — :class:`Tracer` and the live span context manager."""

from __future__ import annotations

import contextvars
import random
from typing import Any, Literal, Protocol, runtime_checkable

from agentrace import context as ctx
from agentrace.config import AgentraceConfig, get_config
from agentrace.spans import Span, SpanStatus, SpanType, Trace, TraceStatus

# ---------------------------------------------------------------------------
# Exporter protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class Exporter(Protocol):
    """Any object with an ``export(trace)`` method qualifies as an exporter."""

    def export(self, trace: Trace) -> None:
        """Persist or display a completed trace."""
        ...


# ---------------------------------------------------------------------------
# Live span — thin wrapper providing the context-manager interface
# ---------------------------------------------------------------------------


class LiveSpan:
    """Wraps a :class:`~agentrace.spans.Span` with a context-manager API.

    Do not instantiate directly; obtain via :meth:`Tracer.span` or
    :meth:`LiveTrace.span`.

    Args:
        span: The underlying span data object.
        trace: The owning trace (needed when finishing).
    """

    def __init__(self, span: Span, trace: LiveTrace) -> None:
        self._span = span
        self._trace = trace
        self._token: contextvars.Token[list[Span]] | None = None

    # ---- Delegation --------------------------------------------------------

    @property
    def span_id(self) -> str:
        return self._span.span_id

    def set_output(self, output: Any) -> None:
        """Record the output for this span."""
        self._span.set_output(output)

    def set_tokens(self, input: int = 0, output: int = 0, total: int | None = None) -> None:  # noqa: A002
        """Record token usage for an LLM span."""
        self._span.set_tokens(input=input, output=output, total=total)

    def set_model(self, model: str, provider: str | None = None) -> None:
        """Set the model and (optionally) provider on this span."""
        self._span.model = model
        if provider:
            self._span.provider = provider

    def set_cost(self, cost_usd: float) -> None:
        """Directly set the USD cost for this span."""
        self._span.cost_usd = cost_usd

    def add_event(self, name: str, **attributes: Any) -> None:
        """Append a timestamped event to this span."""
        self._span.add_event(name, **attributes)

    def set_error(self, error: Exception) -> None:
        """Mark this span as errored."""
        self._span.finish_error(error)

    # ---- Context manager ---------------------------------------------------

    def __enter__(self) -> LiveSpan:
        self._token = ctx.push_span(self._span)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        if exc_val is not None:
            self._span.finish_error(exc_val)
        elif self._span.status == SpanStatus.RUNNING:
            self._span.finish(SpanStatus.OK)
        if self._token is not None:
            ctx.pop_span(self._token)
        return False  # Never suppress exceptions

    # ---- Async context manager ---------------------------------------------

    async def __aenter__(self) -> LiveSpan:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        return self.__exit__(exc_type, exc_val, exc_tb)


# ---------------------------------------------------------------------------
# Live trace — the top-level context manager
# ---------------------------------------------------------------------------


class LiveTrace:
    """Wraps a :class:`~agentrace.spans.Trace` with a context-manager API.

    Obtain via :meth:`Tracer.start_trace` rather than instantiating directly.

    Args:
        trace: The underlying trace data object.
        exporter: Where to send the trace on completion.
        config: Runtime configuration.
    """

    def __init__(
        self,
        trace: Trace,
        exporter: Exporter,
        config: AgentraceConfig,
    ) -> None:
        self._trace = trace
        self._exporter = exporter
        self._config = config
        self._trace_token: contextvars.Token[Trace | None] | None = None

    # ---- Properties --------------------------------------------------------

    @property
    def trace_id(self) -> str:
        return self._trace.trace_id

    # ---- Span factory ------------------------------------------------------

    def span(
        self,
        name: str,
        *,
        span_type: SpanType | str = SpanType.CUSTOM,
        model: str | None = None,
        provider: str | None = None,
        tool_name: str | None = None,
        tool_args: dict[str, Any] | None = None,
        temperature: float | None = None,
    ) -> LiveSpan:
        """Create and return a child :class:`LiveSpan`.

        The new span is registered on the trace immediately so that its
        parent-child relationship is preserved even if the caller does not
        use the context-manager syntax.

        Args:
            name: Human-readable span label.
            span_type: :class:`~agentrace.spans.SpanType` value or its string
                name.
            model: LLM model identifier (e.g. ``"gpt-4"``).
            provider: LLM provider (e.g. ``"openai"``).
            tool_name: Tool name for ``TOOL`` spans.
            tool_args: Tool arguments for ``TOOL`` spans.
            temperature: Sampling temperature for ``LLM`` spans.

        Returns:
            A :class:`LiveSpan` ready to be used as a context manager.
        """
        if isinstance(span_type, str):
            span_type = SpanType(span_type)

        parent_span = ctx.get_current_span()
        parent_span_id = parent_span.span_id if parent_span else None

        span = Span(
            name=name,
            span_type=span_type,
            trace_id=self._trace.trace_id,
            parent_span_id=parent_span_id,
            model=model,
            provider=provider,
            tool_name=tool_name,
            tool_args=tool_args,
            temperature=temperature,
        )

        # Register on trace or parent
        if parent_span is not None:
            parent_span.children.append(span)
        else:
            self._trace.spans.append(span)

        return LiveSpan(span=span, trace=self)

    def set_output(self, output: str) -> None:
        """Record the final trace output."""
        self._trace.set_output(output)

    # ---- Context manager ---------------------------------------------------

    def __enter__(self) -> LiveTrace:
        self._trace_token = ctx.set_current_trace(self._trace)
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        if exc_val is not None:
            self._trace.finish(TraceStatus.FAILED)
        else:
            self._trace.finish(TraceStatus.COMPLETED)

        if self._trace_token is not None:
            ctx.reset_current_trace(self._trace_token)

        self._exporter.export(self._trace)
        return False

    async def __aenter__(self) -> LiveTrace:
        return self.__enter__()

    async def __aexit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        return self.__exit__(exc_type, exc_val, exc_tb)


# ---------------------------------------------------------------------------
# Tracer
# ---------------------------------------------------------------------------


class Tracer:
    """The central tracing object.

    Typically a single module-level instance is used.  The public singleton
    is available as :data:`agentrace.tracer`.

    Args:
        exporter: Where to send completed traces.
        config: Runtime configuration; defaults to the global config.
    """

    def __init__(
        self,
        exporter: Exporter | None = None,
        config: AgentraceConfig | None = None,
    ) -> None:
        self._exporter = exporter
        self._config = config or get_config()

    def _get_exporter(self) -> Exporter:
        """Lazily build the exporter from config if one hasn't been set."""
        if self._exporter is not None:
            return self._exporter
        return self._build_exporter()

    def _build_exporter(self) -> Exporter:
        cfg = self._config
        if cfg.export == "console":
            from agentrace.exporters.console_exporter import ConsoleExporter
            return ConsoleExporter()
        elif cfg.export == "json":
            from agentrace.exporters.json_exporter import JsonExporter
            return JsonExporter(json_path=cfg.json_path)
        else:
            from agentrace.exporters.sqlite_exporter import SQLiteExporter
            return SQLiteExporter(db_path=cfg.db_path)

    def set_exporter(self, exporter: Exporter) -> None:
        """Replace the active exporter.

        Args:
            exporter: New exporter to use.
        """
        self._exporter = exporter

    def start_trace(
        self,
        name: str,
        *,
        input: str = "",  # noqa: A002
        metadata: dict[str, Any] | None = None,
    ) -> LiveTrace:
        """Open a new trace and return it as a context manager.

        Args:
            name: Logical trace name.
            input: Initial user query / trigger.
            metadata: Arbitrary metadata dict.

        Returns:
            :class:`LiveTrace` — use as ``with tracer.start_trace(...) as t``.
        """
        # Sampling
        if random.random() > self._config.sample_rate:
            # Return a no-op trace
            trace = Trace(name=name, input=input, metadata=metadata or {})
            return LiveTrace(trace=trace, exporter=_NoopExporter(), config=self._config)

        trace = Trace(name=name, input=input, metadata=metadata or {})
        return LiveTrace(trace=trace, exporter=self._get_exporter(), config=self._config)

    def get_current_trace(self) -> Trace | None:
        """Return the active :class:`~agentrace.spans.Trace` in this context."""
        return ctx.get_current_trace()

    def get_current_span(self) -> Span | None:
        """Return the innermost active :class:`~agentrace.spans.Span`."""
        return ctx.get_current_span()


class _NoopExporter:
    """Swallowed traces go here (sampling)."""

    def export(self, trace: Trace) -> None:
        pass
