"""LangChain callback handler — traces LangChain chains, LLM calls, and tools.

Usage::

    from agentrace.integrations.langchain_cb import AgentraceCallbackHandler

    handler = AgentraceCallbackHandler()
    chain.invoke({"input": "..."}, config={"callbacks": [handler]})
"""

from __future__ import annotations

from typing import Any
from uuid import UUID

from agentrace import context as ctx
from agentrace._global import _tracer
from agentrace.analyzers.cost_analyzer import calculate_cost
from agentrace.spans import Span, SpanStatus, SpanType

try:
    from langchain.callbacks.base import BaseCallbackHandler
    from langchain_core.outputs import LLMResult
    _LANGCHAIN_AVAILABLE = True
except ImportError:
    # Provide a stub so the module can be imported without langchain installed
    _LANGCHAIN_AVAILABLE = False

    class BaseCallbackHandler:  # type: ignore[no-redef]
        """Stub when langchain is not installed."""
        pass

    class LLMResult:  # type: ignore[no-redef]
        """Stub."""
        pass


class AgentraceCallbackHandler(BaseCallbackHandler):  # type: ignore[misc]
    """LangChain callback handler that records every chain/LLM/tool event.

    Attach to any LangChain chain or agent::

        handler = AgentraceCallbackHandler(trace_name="my_chain")
        chain.invoke({...}, config={"callbacks": [handler]})

    Args:
        trace_name: Name of the top-level trace.  Defaults to
            ``"langchain_trace"``.
    """

    def __init__(self, trace_name: str = "langchain_trace") -> None:
        super().__init__()
        self.trace_name = trace_name
        self._live_trace: Any = None
        self._span_map: dict[str, Span] = {}  # run_id → Span

    # ------------------------------------------------------------------ #
    # Chain callbacks                                                      #
    # ------------------------------------------------------------------ #

    def on_chain_start(
        self,
        serialized: dict[str, Any],
        inputs: dict[str, Any],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        name = _chain_name(serialized)

        if parent_run_id is None:
            # Top-level chain — start a trace
            input_str = str(inputs)[:500]
            self._live_trace = _tracer.start_trace(self.trace_name, input=input_str)
            self._live_trace.__enter__()

        trace = ctx.get_current_trace()
        if trace is None:
            return

        parent_id = str(parent_run_id) if parent_run_id else None
        parent_span = self._span_map.get(parent_id) if parent_id else None

        span = Span(
            name=name,
            span_type=SpanType.CHAIN,
            trace_id=trace.trace_id,
            parent_span_id=parent_span.span_id if parent_span else None,
            input_data=inputs,
        )

        if parent_span is not None:
            parent_span.children.append(span)
        else:
            trace.spans.append(span)

        self._span_map[str(run_id)] = span

    def on_chain_end(
        self,
        outputs: dict[str, Any],
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        span = self._span_map.get(str(run_id))
        if span:
            span.output_data = outputs
            span.finish(SpanStatus.OK)

        # Close the top-level trace when the root chain finishes
        parent_run_id = kwargs.get("parent_run_id")
        if parent_run_id is None and self._live_trace is not None:
            if isinstance(outputs, dict):
                output_str = str(outputs.get("output", outputs))[:500]
                self._live_trace.set_output(output_str)
            self._live_trace.__exit__(None, None, None)
            self._live_trace = None

    def on_chain_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        span = self._span_map.get(str(run_id))
        if span:
            span.finish_error(error)

        parent_run_id = kwargs.get("parent_run_id")
        if parent_run_id is None and self._live_trace is not None:
            self._live_trace.__exit__(type(error), error, error.__traceback__)
            self._live_trace = None

    # ------------------------------------------------------------------ #
    # LLM callbacks                                                        #
    # ------------------------------------------------------------------ #

    def on_llm_start(
        self,
        serialized: dict[str, Any],
        prompts: list[str],
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        trace = ctx.get_current_trace()
        if trace is None:
            return

        model = _extract_model(serialized, kwargs)
        parent_id = str(parent_run_id) if parent_run_id else None
        parent_span = self._span_map.get(parent_id) if parent_id else None

        span = Span(
            name=f"llm:{model}",
            span_type=SpanType.LLM,
            trace_id=trace.trace_id,
            parent_span_id=parent_span.span_id if parent_span else None,
            model=model,
            input_data=prompts,
        )

        if parent_span is not None:
            parent_span.children.append(span)
        else:
            trace.spans.append(span)

        span.add_event("llm_start", prompt_count=len(prompts))
        self._span_map[str(run_id)] = span

    def on_llm_end(
        self,
        response: Any,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        span = self._span_map.get(str(run_id))
        if span is None:
            return

        # Try to extract token usage from LLMResult
        try:
            llm_output = getattr(response, "llm_output", {}) or {}
            usage = llm_output.get("token_usage", {}) or {}
            input_tokens = usage.get("prompt_tokens", 0) or 0
            output_tokens = usage.get("completion_tokens", 0) or 0
            if input_tokens or output_tokens:
                span.set_tokens(input=input_tokens, output=output_tokens)
                if span.model:
                    span.cost_usd = calculate_cost(span.model, input_tokens, output_tokens)
        except Exception:
            pass

        # Capture output text
        try:
            gens = getattr(response, "generations", [[]])
            if gens and gens[0]:
                span.output_data = getattr(gens[0][0], "text", str(gens[0][0]))
        except Exception:
            pass

        span.finish(SpanStatus.OK)

    def on_llm_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        span = self._span_map.get(str(run_id))
        if span:
            span.finish_error(error)

    # ------------------------------------------------------------------ #
    # Tool callbacks                                                       #
    # ------------------------------------------------------------------ #

    def on_tool_start(
        self,
        serialized: dict[str, Any],
        input_str: str,
        *,
        run_id: UUID,
        parent_run_id: UUID | None = None,
        **kwargs: Any,
    ) -> None:
        trace = ctx.get_current_trace()
        if trace is None:
            return

        tool_name = serialized.get("name", "unknown_tool")
        parent_id = str(parent_run_id) if parent_run_id else None
        parent_span = self._span_map.get(parent_id) if parent_id else None

        span = Span(
            name=f"tool:{tool_name}",
            span_type=SpanType.TOOL,
            trace_id=trace.trace_id,
            parent_span_id=parent_span.span_id if parent_span else None,
            tool_name=tool_name,
            input_data=input_str,
        )

        if parent_span is not None:
            parent_span.children.append(span)
        else:
            trace.spans.append(span)

        self._span_map[str(run_id)] = span

    def on_tool_end(
        self,
        output: str,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        span = self._span_map.get(str(run_id))
        if span:
            span.output_data = output
            span.finish(SpanStatus.OK)

    def on_tool_error(
        self,
        error: BaseException,
        *,
        run_id: UUID,
        **kwargs: Any,
    ) -> None:
        span = self._span_map.get(str(run_id))
        if span:
            span.finish_error(error)


def _chain_name(serialized: dict[str, Any]) -> str:
    name = serialized.get("name") or serialized.get("id", ["chain"])[-1]
    return str(name)


def _extract_model(serialized: dict[str, Any], kwargs: dict[str, Any]) -> str:
    # Try invocation params first (most reliable)
    inv = kwargs.get("invocation_params") or {}
    if isinstance(inv, dict):
        model = inv.get("model") or inv.get("model_name") or inv.get("model_id")
        if model:
            return str(model)
    # Fall back to serialized kwargs
    skw = serialized.get("kwargs", {}) or {}
    model = skw.get("model_name") or skw.get("model")
    return str(model) if model else "unknown"
