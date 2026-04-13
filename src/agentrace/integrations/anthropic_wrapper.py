"""Anthropic auto-instrumentation — monkey-patches ``anthropic.messages.create``.

Call :func:`patch_anthropic` once at startup to automatically trace every
Anthropic API call without any other code changes.
"""

from __future__ import annotations

import functools
from typing import Any

from agentrace import context as ctx
from agentrace._global import _tracer
from agentrace.analyzers.cost_analyzer import calculate_cost
from agentrace.spans import Span, SpanStatus, SpanType

_original_create: Any | None = None
_original_async_create: Any | None = None
_patched = False


def patch_anthropic() -> None:
    """Monkey-patch ``anthropic.messages.create`` (sync and async).

    After calling this function every Anthropic messages call is
    automatically captured as a span.

    Raises:
        ImportError: If the ``anthropic`` package is not installed.
    """
    global _original_create, _original_async_create, _patched
    if _patched:
        return

    try:
        import anthropic
    except ImportError as exc:
        raise ImportError("anthropic is not installed. Run: pip install anthropic") from exc

    _original_create = anthropic.Anthropic.messages.create
    _original_async_create = anthropic.AsyncAnthropic.messages.create

    @functools.wraps(_original_create)
    def _patched_create(self_ref: Any, **kwargs: Any) -> Any:
        return _trace_anthropic_call(kwargs, original=_original_create, self_ref=self_ref)

    @functools.wraps(_original_async_create)
    async def _patched_async_create(self_ref: Any, **kwargs: Any) -> Any:
        return await _trace_anthropic_call_async(kwargs, original=_original_async_create, self_ref=self_ref)

    anthropic.Anthropic.messages.create = _patched_create
    anthropic.AsyncAnthropic.messages.create = _patched_async_create
    _patched = True


def unpatch_anthropic() -> None:
    """Restore the original ``anthropic.messages.create``."""
    global _original_create, _original_async_create, _patched
    if not _patched:
        return
    try:
        import anthropic
        if _original_create is not None:
            anthropic.Anthropic.messages.create = _original_create
        if _original_async_create is not None:
            anthropic.AsyncAnthropic.messages.create = _original_async_create
    except ImportError:
        pass
    _patched = False


def _build_span(kwargs: dict[str, Any]) -> tuple[Span, Any]:
    model = kwargs.get("model", "unknown")
    messages = kwargs.get("messages", [])
    system = kwargs.get("system", "")

    trace = ctx.get_current_trace()
    parent = ctx.get_current_span()

    auto_trace = None
    if trace is None:
        last_user = _extract_last_user_message(messages)
        live = _tracer.start_trace("anthropic_completion", input=last_user)
        live.__enter__()
        trace = live._trace
        auto_trace = live

    span = Span(
        name=f"llm:{model}",
        span_type=SpanType.LLM,
        trace_id=trace.trace_id,
        parent_span_id=parent.span_id if parent else None,
        model=model,
        provider="anthropic",
        input_data={"messages": messages, "system": system} if system else messages,
    )

    if parent is not None:
        parent.children.append(span)
    else:
        trace.spans.append(span)

    span.add_event("request_sent", model=model, message_count=len(messages))
    return span, auto_trace


def _finish_span(span: Span, response: Any, auto_trace: Any) -> None:
    usage = getattr(response, "usage", None)
    if usage:
        input_tokens = getattr(usage, "input_tokens", 0) or 0
        output_tokens = getattr(usage, "output_tokens", 0) or 0
        span.set_tokens(input=input_tokens, output=output_tokens)
        if span.model:
            span.cost_usd = calculate_cost(span.model, input_tokens, output_tokens)

    content = getattr(response, "content", [])
    if content:
        first = content[0]
        span.output_data = getattr(first, "text", str(first))

    span.add_event("response_received", stop_reason=getattr(response, "stop_reason", None))
    span.finish(SpanStatus.OK)

    if auto_trace is not None:
        auto_trace.__exit__(None, None, None)


def _trace_anthropic_call(kwargs: dict[str, Any], original: Any, self_ref: Any) -> Any:
    span, auto_trace = _build_span(kwargs)
    token = ctx.push_span(span)
    try:
        response = original(self_ref, **kwargs)
        _finish_span(span, response, auto_trace)
        return response
    except Exception as exc:
        span.finish_error(exc)
        if auto_trace is not None:
            auto_trace.__exit__(type(exc), exc, exc.__traceback__)
        raise
    finally:
        ctx.pop_span(token)


async def _trace_anthropic_call_async(kwargs: dict[str, Any], original: Any, self_ref: Any) -> Any:
    span, auto_trace = _build_span(kwargs)
    token = ctx.push_span(span)
    try:
        response = await original(self_ref, **kwargs)
        _finish_span(span, response, auto_trace)
        return response
    except Exception as exc:
        span.finish_error(exc)
        if auto_trace is not None:
            await auto_trace.__aexit__(type(exc), exc, exc.__traceback__)
        raise
    finally:
        ctx.pop_span(token)


def _extract_last_user_message(messages: list[Any]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            if isinstance(content, list):
                for block in content:
                    if isinstance(block, dict) and block.get("type") == "text":
                        return str(block.get("text", ""))[:500]
            return str(content)[:500]
    return ""
