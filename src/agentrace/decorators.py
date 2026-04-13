"""``@trace`` decorator — the simplest way to add observability."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

from agentrace.spans import SpanType

F = TypeVar("F", bound=Callable[..., Any])  # noqa: UP047


def trace(  # noqa: UP047
    func: F | None = None,
    *,
    name: str | None = None,
    span_type: SpanType | str = SpanType.CUSTOM,
    capture_args: bool = True,
    capture_result: bool = True,
) -> Any:
    """Decorator that wraps a function in a new trace.

    Can be used with or without arguments::

        @trace
        def my_func(): ...

        @trace(name="custom_name")
        def my_func(): ...

    If called inside an existing trace the decorated function opens a *span*
    rather than a new top-level trace so that nesting works naturally.

    Args:
        func: The function to wrap (when used without parentheses).
        name: Custom trace / span name; defaults to the function's qualified
            name.
        span_type: Span type for the inner span when nested inside a trace.
        capture_args: Whether to record the call arguments as span input.
        capture_result: Whether to record the return value as span output.

    Returns:
        A wrapped callable with the same signature as *func*.
    """
    def decorator(fn: F) -> F:
        trace_name = name or f"{fn.__qualname__}"

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                return await _run_async(fn, args, kwargs, trace_name, span_type, capture_args, capture_result)
            return async_wrapper  # type: ignore[return-value]
        else:
            @functools.wraps(fn)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                return _run_sync(fn, args, kwargs, trace_name, span_type, capture_args, capture_result)
            return sync_wrapper  # type: ignore[return-value]

    if func is not None:
        return decorator(func)
    return decorator


def _build_input_str(fn: Callable[..., Any], args: tuple[Any, ...], kwargs: dict[str, Any]) -> str:
    """Produce a concise input string from call arguments."""
    try:
        sig = inspect.signature(fn)
        bound = sig.bind(*args, **kwargs)
        bound.apply_defaults()
        parts = [f"{k}={repr(v)[:200]}" for k, v in bound.arguments.items()]
        return ", ".join(parts)
    except Exception:
        return repr(args)[:500]


def _run_sync(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    trace_name: str,
    span_type: SpanType | str,
    capture_args: bool,
    capture_result: bool,
) -> Any:
    from agentrace import context as ctx
    from agentrace._global import _tracer

    input_str = _build_input_str(fn, args, kwargs) if capture_args else ""

    existing_trace = ctx.get_current_trace()
    if existing_trace is not None:
        # Nested — create a child span without starting a new trace
        from agentrace.spans import Span
        parent = ctx.get_current_span()
        inner_span = Span(
            name=trace_name,
            span_type=SpanType(span_type) if isinstance(span_type, str) else span_type,
            trace_id=existing_trace.trace_id,
            parent_span_id=parent.span_id if parent else None,
        )
        if capture_args:
            inner_span.input_data = input_str
        if parent is not None:
            parent.children.append(inner_span)
        else:
            existing_trace.spans.append(inner_span)

        token = ctx.push_span(inner_span)
        try:
            result = fn(*args, **kwargs)
            inner_span.finish()
            if capture_result:
                inner_span.output_data = repr(result)[:2000]
            return result
        except Exception as exc:
            inner_span.finish_error(exc)
            raise
        finally:
            ctx.pop_span(token)
    else:
        with _tracer.start_trace(trace_name, input=input_str) as t:
            try:
                result = fn(*args, **kwargs)
                if capture_result:
                    t.set_output(repr(result)[:2000])
                return result
            except Exception:
                raise


async def _run_async(
    fn: Callable[..., Any],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
    trace_name: str,
    span_type: SpanType | str,
    capture_args: bool,
    capture_result: bool,
) -> Any:
    from agentrace import context as ctx
    from agentrace._global import _tracer

    input_str = _build_input_str(fn, args, kwargs) if capture_args else ""

    existing_trace = ctx.get_current_trace()
    if existing_trace is not None:
        parent = ctx.get_current_span()
        from agentrace.spans import Span
        span = Span(
            name=trace_name,
            span_type=SpanType(span_type) if isinstance(span_type, str) else span_type,
            trace_id=existing_trace.trace_id,
            parent_span_id=parent.span_id if parent else None,
        )
        if capture_args:
            span.input_data = input_str
        if parent is not None:
            parent.children.append(span)
        else:
            existing_trace.spans.append(span)

        token = ctx.push_span(span)
        try:
            result = await fn(*args, **kwargs)
            span.finish()
            if capture_result:
                span.output_data = repr(result)[:2000]
            return result
        except Exception as exc:
            span.finish_error(exc)
            raise
        finally:
            ctx.pop_span(token)
    else:
        async with _tracer.start_trace(trace_name, input=input_str) as t:
            try:
                result = await fn(*args, **kwargs)
                if capture_result:
                    t.set_output(repr(result)[:2000])
                return result
            except Exception:
                raise
