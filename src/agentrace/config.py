"""Global configuration via Pydantic Settings.

All fields can be overridden with environment variables using the
``AGENTRACE_`` prefix, e.g. ``AGENTRACE_DB_PATH=./prod.db``.
"""

from __future__ import annotations

from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class AgentraceConfig(BaseSettings):
    """Runtime configuration for agentrace.

    Args:
        export: Where to write completed traces.
        db_path: Path for the SQLite database (used when ``export="sqlite"``).
        json_path: Path for the JSON Lines file (used when ``export="json"``).
        capture_inputs: Whether to store prompt / tool-input content.
        capture_outputs: Whether to store response / tool-output content.
        max_content_length: Truncation limit for stored content strings.
        server_port: Port for the ``agentrace serve`` web UI.
        sample_rate: Fraction of traces to capture (1.0 = all).
    """

    model_config = SettingsConfigDict(env_prefix="AGENTRACE_")

    # Storage
    export: Literal["sqlite", "json", "console"] = "sqlite"
    db_path: str = "./agentrace.db"
    json_path: str = "./traces.jsonl"

    # Capture behaviour
    capture_inputs: bool = True
    capture_outputs: bool = True
    max_content_length: int = 10_000

    # Server
    server_port: int = 8585

    # Sampling
    sample_rate: float = 1.0


# Module-level singleton — replaced by configure()
_config = AgentraceConfig()


def get_config() -> AgentraceConfig:
    """Return the active :class:`AgentraceConfig` instance."""
    return _config


def set_config(config: AgentraceConfig) -> None:
    """Replace the active configuration.

    Args:
        config: New configuration object.
    """
    global _config
    _config = config
