"""OpenAI auto-instrumentation — monkey-patches ``openai.chat.completions.create``.

Call :func:`patch_openai` once at startup to automatically trace every
OpenAI API call without any other code changes.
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


def patch_openai() -> None:
    """Monkey-patch ``openai.chat.completions.create`` (sync and async).

    After calling this function every OpenAI chat completion call is
    automatically captured as a span.  If no trace is currently active
    a new top-level trace is created automatically.

    Raises:
        ImportError: If the ``openai`` package is not installed.
    """
    global _original_create, _original_async_create, _patched
    if _patched:
        return

    try:
        import openai
    except ImportError as exc:
        raise ImportError("openai is not installed. Run: pip install openai") from exc

    _original_create = openai.chat.completions.create
    _original_async_create = openai.chat.completions.AsyncCompletions.create

    @functools.wraps(_original_create)
    def _patched_create(self_or_cls: Any = None, /, **kwargs: Any) -> Any:
        return _trace_openai_call(kwargs, async_mode=False, original=_original_create, self_ref=self_or_cls)

    @functools.wraps(_original_async_create)
    async def _patched_async_create(self_or_cls: Any = None, /, **kwargs: Any) -> Any:
        return await _trace_openai_call_async(kwargs, original=_original_async_create, self_ref=self_or_cls)

    openai.chat.completions.create = _patched_create
    openai.chat.completions.AsyncCompletions.create = _patched_async_create
    _patched = True


def unpatch_openai() -> None:
    """Restore the original ``openai.chat.completions.create``."""
    global _original_create, _original_async_create, _patched
    if not _patched:
        return
    try:
        import openai
        if _original_create is not None:
            openai.chat.completions.create = _original_create
        if _original_async_create is not None:
            openai.chat.completions.AsyncCompletions.create = _original_async_create
    except ImportError:
        pass
    _patched = False


def _build_span(kwargs: dict[str, Any]) -> tuple[Span, Any]:
    """Create a span for an OpenAI chat completion call."""
    model = kwargs.get("model", "unknown")
    messages = kwargs.get("messages", [])
    temperature = kwargs.get("temperature")

    trace = ctx.get_current_trace()
    parent = ctx.get_current_span()

    if trace is None:
        # Auto-create a trace
        live = _tracer.start_trace("openai_completion", input=_extract_last_user_message(messages))
        live.__enter__()
        trace = live._trace
        _auto_trace = live
    else:
        _auto_trace = None

    span = Span(
        name=f"llm:{model}",
        span_type=SpanType.LLM,
        trace_id=trace.trace_id,
        parent_span_id=parent.span_id if parent else None,
        model=model,
        provider="openai",
        temperature=temperature,
        input_data=messages,
    )

    if parent is not None:
        parent.children.append(span)
    else:
        trace.spans.append(span)

    span.add_event("request_sent", model=model, message_count=len(messages))
    return span, _auto_trace


def _finish_span(span: Span, response: Any, auto_trace: Any) -> None:
    """Populate span fields from the OpenAI response and close it."""
    usage = getattr(response, "usage", None)
    if usage:
        input_tokens = getattr(usage, "prompt_tokens", 0) or 0
        output_tokens = getattr(usage, "completion_tokens", 0) or 0
        span.set_tokens(input=input_tokens, output=output_tokens)
        if span.model:
            span.cost_usd = calculate_cost(span.model, input_tokens, output_tokens)

    choices = getattr(response, "choices", [])
    if choices:
        content = getattr(choices[0].message, "content", None)
        span.output_data = content

    span.add_event("response_received", finish_reason=getattr(choices[0], "finish_reason", None) if choices else None)
    span.finish(SpanStatus.OK)

    if auto_trace is not None:
        auto_trace.__exit__(None, None, None)


def _trace_openai_call(kwargs: dict[str, Any], async_mode: bool, original: Any, self_ref: Any) -> Any:
    span, auto_trace = _build_span(kwargs)
    token = ctx.push_span(span)
    try:
        if self_ref is not None:
            response = original(self_ref, **kwargs)
        else:
            response = original(**kwargs)
        _finish_span(span, response, auto_trace)
        return response
    except Exception as exc:
        span.finish_error(exc)
        if auto_trace is not None:
            auto_trace.__exit__(type(exc), exc, exc.__traceback__)
        raise
    finally:
        ctx.pop_span(token)


async def _trace_openai_call_async(kwargs: dict[str, Any], original: Any, self_ref: Any) -> Any:
    span, auto_trace = _build_span(kwargs)
    token = ctx.push_span(span)
    try:
        if self_ref is not None:
            response = await original(self_ref, **kwargs)
        else:
            response = await original(**kwargs)
        _finish_span(span, response, auto_trace)
        return response
    except Exception as exc:
        span.finish_error(exc)
        if auto_trace is not None:
            await auto_trace.__aexit__(type(exc), exc, exc.__traceback__)
        raise
    finally:
        ctx.pop_span(token)


def _extract_last_user_message(messages: list[dict[str, Any]]) -> str:
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            content = msg.get("content", "")
            return str(content)[:500]
    return ""
