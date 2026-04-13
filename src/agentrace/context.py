"""Trace context propagation — thread-local and asyncio-compatible.

The context stack tracks the *current* active trace and span so that
nested spans can automatically find their parent without requiring the
caller to pass IDs explicitly.
"""

from __future__ import annotations

import contextvars

from agentrace.spans import Span, Trace

# ---------------------------------------------------------------------------
# ContextVar-based storage (works for both threads and asyncio tasks)
# ---------------------------------------------------------------------------

_current_trace: contextvars.ContextVar[Trace | None] = contextvars.ContextVar(
    "_current_trace", default=None
)

_span_stack: contextvars.ContextVar[list[Span]] = contextvars.ContextVar(
    "_span_stack"
)


def get_current_trace() -> Trace | None:
    """Return the trace that is active in the current execution context."""
    return _current_trace.get()


def set_current_trace(trace: Trace | None) -> contextvars.Token[Trace | None]:
    """Set the active trace for the current execution context.

    Args:
        trace: Trace to activate, or ``None`` to clear.

    Returns:
        A :class:`contextvars.Token` that can be used to restore the
        previous value via :func:`reset_current_trace`.
    """
    return _current_trace.set(trace)


def reset_current_trace(token: contextvars.Token[Trace | None]) -> None:
    """Restore the previous trace using the token returned by :func:`set_current_trace`."""
    _current_trace.reset(token)


def get_span_stack() -> list[Span]:
    """Return a **copy** of the current span stack (bottom = root, top = active)."""
    return list(_span_stack.get([]))


def get_current_span() -> Span | None:
    """Return the innermost active span, or ``None`` if no span is open."""
    stack = _span_stack.get([])
    return stack[-1] if stack else None


def push_span(span: Span) -> contextvars.Token[list[Span]]:
    """Push *span* onto the span stack.

    Args:
        span: The span that is now active.

    Returns:
        A token for restoring the previous stack.
    """
    new_stack = list(_span_stack.get([])) + [span]
    return _span_stack.set(new_stack)


def pop_span(token: contextvars.Token[list[Span]]) -> None:
    """Pop the span pushed with *token*, restoring the previous stack.

    Args:
        token: Token returned by the matching :func:`push_span` call.
    """
    _span_stack.reset(token)
