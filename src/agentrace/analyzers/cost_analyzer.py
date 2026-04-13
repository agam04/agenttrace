"""Cost analyzer — token usage to USD cost calculation."""

from __future__ import annotations

from typing import Any

# Pricing table: model → (input $/1k tokens, output $/1k tokens)
# Prices as of early 2025; update as needed.
MODEL_PRICING: dict[str, tuple[float, float]] = {
    # OpenAI
    "gpt-4": (0.03, 0.06),
    "gpt-4-turbo": (0.01, 0.03),
    "gpt-4o": (0.005, 0.015),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-3.5-turbo": (0.0005, 0.0015),
    # Anthropic
    "claude-opus-4-6": (0.015, 0.075),
    "claude-sonnet-4-6": (0.003, 0.015),
    "claude-haiku-4-5": (0.00025, 0.00125),
    "claude-3-opus-20240229": (0.015, 0.075),
    "claude-3-sonnet-20240229": (0.003, 0.015),
    "claude-3-haiku-20240307": (0.00025, 0.00125),
    # Google
    "gemini-1.5-pro": (0.00125, 0.005),
    "gemini-1.5-flash": (0.000075, 0.0003),
}


def calculate_cost(
    model: str,
    input_tokens: int,
    output_tokens: int,
) -> float | None:
    """Return the estimated USD cost for an LLM call.

    Performs a prefix match so that ``"gpt-4o-mini-2024-07-18"`` resolves to
    ``"gpt-4o-mini"`` pricing.

    Args:
        model: Model identifier string.
        input_tokens: Number of prompt tokens.
        output_tokens: Number of completion tokens.

    Returns:
        Estimated cost in USD, or ``None`` if the model is unknown.
    """
    pricing = _find_pricing(model)
    if pricing is None:
        return None
    input_price, output_price = pricing
    return (input_tokens / 1000 * input_price) + (output_tokens / 1000 * output_price)


def _find_pricing(model: str) -> tuple[float, float] | None:
    model_lower = model.lower()
    # Exact match first
    if model_lower in MODEL_PRICING:
        return MODEL_PRICING[model_lower]
    # Prefix match
    for key, value in MODEL_PRICING.items():
        if model_lower.startswith(key):
            return value
    # Partial match
    for key, value in MODEL_PRICING.items():
        if key in model_lower:
            return value
    return None


class CostAnalyzer:
    """Analyse cost data from an :class:`~agentrace.exporters.sqlite_exporter.SQLiteExporter`.

    Args:
        exporter: A :class:`~agentrace.exporters.sqlite_exporter.SQLiteExporter`
            instance.
    """

    def __init__(self, exporter: Any) -> None:
        self._exporter = exporter

    def total_cost(self) -> float:
        """Return the total cost across all stored traces (USD).

        Returns:
            Sum of ``total_cost_usd`` for all traces.
        """
        stats = self._exporter.get_stats()
        return stats.get("total_cost_usd") or 0.0

    def cost_by_model(self) -> list[dict[str, Any]]:
        """Return cost broken down per model.

        Returns:
            List of dicts with ``model``, ``total_cost_usd``, ``total_tokens``,
            ``span_count``.
        """
        return list(self._exporter.get_cost_by_model())

    def average_cost_per_trace(self) -> float:
        """Return the average cost per trace (USD).

        Returns:
            Average USD cost, or ``0.0`` if no traces exist.
        """
        stats = self._exporter.get_stats()
        total = stats.get("total_traces") or 0
        cost = stats.get("total_cost_usd") or 0.0
        return round(cost / total, 6) if total > 0 else 0.0

    @staticmethod
    def estimate(model: str, input_tokens: int, output_tokens: int) -> float | None:
        """Estimate the cost of a single LLM call without storing anything.

        Args:
            model: Model identifier.
            input_tokens: Prompt token count.
            output_tokens: Completion token count.

        Returns:
            Estimated USD cost, or ``None`` if pricing is unknown.
        """
        return calculate_cost(model, input_tokens, output_tokens)

    @staticmethod
    def update_pricing(model: str, input_per_1k: float, output_per_1k: float) -> None:
        """Add or update the pricing for a model.

        Args:
            model: Model identifier key.
            input_per_1k: Input token cost per 1 000 tokens (USD).
            output_per_1k: Output token cost per 1 000 tokens (USD).
        """
        MODEL_PRICING[model.lower()] = (input_per_1k, output_per_1k)
