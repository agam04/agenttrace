"""Global tracer singleton — shared across the entire process."""

from __future__ import annotations

from agentrace.tracer import Tracer

_tracer = Tracer()
