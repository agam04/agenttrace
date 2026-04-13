"""Console exporter — pretty-prints traces to the terminal using Rich."""

from __future__ import annotations

from rich.console import Console
from rich.text import Text
from rich.tree import Tree

from agentrace.spans import Span, SpanStatus, SpanType, Trace, TraceStatus

# Model-colour mapping for visual distinction
_MODEL_COLOURS: dict[str, str] = {
    "gpt-4": "bright_cyan",
    "gpt-4o": "bright_cyan",
    "gpt-3.5-turbo": "cyan",
    "claude-opus": "bright_magenta",
    "claude-sonnet": "magenta",
    "claude-haiku": "bright_blue",
}

_SPAN_TYPE_ICONS: dict[SpanType, str] = {
    SpanType.LLM: "🤖",
    SpanType.TOOL: "🔧",
    SpanType.RETRIEVAL: "🔍",
    SpanType.CHAIN: "⛓",
    SpanType.CUSTOM: "◆",
}


def _format_duration(ms: float) -> str:
    if ms >= 1000:
        return f"{ms / 1000:.2f}s"
    return f"{ms:.0f}ms"


def _format_cost(usd: float | None) -> str:
    if usd is None or usd == 0:
        return ""
    return f" (${usd:.4f})"


def _span_label(span: Span) -> Text:
    """Build a Rich :class:`~rich.text.Text` label for a single span."""
    icon = _SPAN_TYPE_ICONS.get(span.span_type, "·")
    status_mark = "✓" if span.status == SpanStatus.OK else "✗"
    colour = "green" if span.status == SpanStatus.OK else "red"

    label = Text()
    label.append(f"{icon} ", style="bold")
    label.append(f"{span.span_type.value}: ", style="dim")
    label.append(span.name, style="bold white")

    if span.duration_ms:
        label.append(f" [{_format_duration(span.duration_ms)}]", style="yellow")

    if span.total_tokens:
        label.append(f" {span.input_tokens or '?'}→{span.output_tokens or '?'} tok", style="blue")

    cost_str = _format_cost(span.cost_usd)
    if cost_str:
        label.append(cost_str, style="green")

    if span.model:
        model_colour = next(
            (v for k, v in _MODEL_COLOURS.items() if k in (span.model or "")),
            "white",
        )
        label.append(f" [{span.model}]", style=model_colour)

    label.append(f" {status_mark}", style=colour)

    if span.status == SpanStatus.ERROR and span.error_message:
        label.append(f"\n    ↳ {span.error_message[:120]}", style="red")

    return label


def _add_spans_to_tree(tree: Tree, spans: list[Span]) -> None:
    for span in spans:
        branch = tree.add(_span_label(span))
        if span.output_data and isinstance(span.output_data, str):
            preview = span.output_data[:100].replace("\n", " ")
            branch.add(Text(f'"{preview}…"' if len(span.output_data) > 100 else f'"{preview}"', style="dim italic"))
        _add_spans_to_tree(branch, span.children)


class ConsoleExporter:
    """Prints a colour-coded span tree to the terminal via Rich.

    Args:
        console: A :class:`rich.console.Console` instance.  A new one
            targeting *stdout* is created when omitted.
    """

    def __init__(self, console: Console | None = None) -> None:
        self.console = console or Console()

    def export(self, trace: Trace) -> None:
        """Render *trace* to the terminal.

        Args:
            trace: The finished :class:`~agentrace.spans.Trace` to display.
        """
        status_icon = "✓" if trace.status == TraceStatus.COMPLETED else "✗"
        status_colour = "green" if trace.status == TraceStatus.COMPLETED else "red"
        duration = _format_duration(trace.total_duration_ms)

        root_label = Text()
        root_label.append("Trace: ", style="bold dim")
        root_label.append(trace.name, style="bold white")
        root_label.append(f" [{duration}]", style="yellow")
        root_label.append(f" {status_icon}", style=status_colour)

        tree = Tree(root_label)

        if trace.input:
            preview = trace.input[:80].replace("\n", " ")
            tree.add(Text(f"Input: {preview}", style="dim italic"))

        _add_spans_to_tree(tree, trace.spans)

        # Summary footer
        footer = Text()
        footer.append("  Total: ", style="dim")
        if trace.total_tokens:
            footer.append(f"{trace.total_tokens} tokens", style="blue")
            footer.append(" · ", style="dim")
        if trace.total_cost_usd:
            footer.append(f"${trace.total_cost_usd:.4f}", style="green")
            footer.append(" · ", style="dim")
        footer.append(duration, style="yellow")

        self.console.print()
        self.console.print(tree)
        self.console.print(footer)
        self.console.print()
