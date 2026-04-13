"""agentrace — lightweight tracing and observability for AI agents.

Quick start::

    from agentrace import trace, configure

    configure(export="console")

    @trace(name="my_agent")
    def run_agent(query: str) -> str:
        ...
"""

from __future__ import annotations

from typing import Literal

from agentrace._global import _tracer
from agentrace.config import AgentraceConfig
from agentrace.decorators import trace
from agentrace.spans import SpanType, TraceStatus
from agentrace.tracer import Tracer

__version__ = "0.1.0"
__all__ = [
    "trace",
    "configure",
    "tracer",
    "Tracer",
    "AgentraceConfig",
    "SpanType",
    "TraceStatus",
    "__version__",
]

# Public tracer singleton
tracer = _tracer


def configure(
    export: Literal["sqlite", "json", "console"] = "sqlite",
    db_path: str = "./agentrace.db",
    json_path: str = "./traces.jsonl",
    capture_inputs: bool = True,
    capture_outputs: bool = True,
    max_content_length: int = 10_000,
    server_port: int = 8585,
    sample_rate: float = 1.0,
) -> None:
    """Configure the global tracer.

    Call this once at the top of your application before tracing anything.

    Args:
        export: Storage backend — ``"sqlite"`` (default), ``"json"``, or
            ``"console"`` (pretty-prints with Rich).
        db_path: Path for the SQLite database file.
        json_path: Path for the JSON Lines output file.
        capture_inputs: Record prompt / tool-input content.
        capture_outputs: Record response / tool-output content.
        max_content_length: Truncation limit for stored content strings.
        server_port: Port used by ``agentrace serve``.
        sample_rate: Fraction of traces to capture (``1.0`` = all).

    Example::

        configure(export="sqlite", db_path="./prod_traces.db")
    """
    from agentrace.config import set_config

    config = AgentraceConfig(
        export=export,
        db_path=db_path,
        json_path=json_path,
        capture_inputs=capture_inputs,
        capture_outputs=capture_outputs,
        max_content_length=max_content_length,
        server_port=server_port,
        sample_rate=sample_rate,
    )
    set_config(config)
    _tracer._config = config
    _tracer._exporter = None
