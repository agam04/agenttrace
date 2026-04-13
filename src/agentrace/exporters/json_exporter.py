"""JSON Lines exporter — one trace per line for log aggregation pipelines."""

from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from threading import Lock
from typing import Any

from agentrace.spans import Trace


def _default_serializer(obj: Any) -> Any:
    """JSON serializer for types not handled by default."""
    if isinstance(obj, datetime):
        return obj.isoformat()
    if hasattr(obj, "value"):  # Enum
        return obj.value
    return str(obj)


class JsonExporter:
    """Appends each completed trace as a JSON line to a ``.jsonl`` file.

    This format is compatible with Datadog log ingestion, AWS CloudWatch
    Logs Insights, ELK Stack, and most log aggregation tools.

    Args:
        json_path: Filesystem path for the JSON Lines output file.
            Defaults to ``"./traces.jsonl"``.
    """

    def __init__(self, json_path: str = "./traces.jsonl") -> None:
        self.json_path = Path(json_path)
        self._lock = Lock()

    def export(self, trace: Trace) -> None:
        """Append *trace* as a single JSON line.

        Args:
            trace: The finished :class:`~agentrace.spans.Trace` to write.
        """
        trace_dict = asdict(trace)
        line = json.dumps(trace_dict, default=_default_serializer)
        with self._lock:
            with self.json_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
