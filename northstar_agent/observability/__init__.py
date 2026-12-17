"""Observability package for Northstar Retail Ops Agent (PII, JSON logging, tracing)."""

from __future__ import annotations

from northstar_agent.observability.logging import (
    build_json_formatter,
    configure_logging,
    get_logger,
    log_tool_intent,
    log_tool_outcome,
)
from northstar_agent.observability.pii import (
    ADDRESS_REDACTED,
    CARD_REDACTED,
    EMAIL_REDACTED,
    PHONE_REDACTED,
    CloudDlpRedactor,
    redact_payload,
    redact_text,
)
from northstar_agent.observability.tracing import (
    clear_exported_spans,
    configure_tracing,
    get_current_trace_id,
    get_exported_spans,
    get_tracer,
)

__all__ = [
    "ADDRESS_REDACTED",
    "CARD_REDACTED",
    "CloudDlpRedactor",
    "EMAIL_REDACTED",
    "PHONE_REDACTED",
    "build_json_formatter",
    "clear_exported_spans",
    "configure_logging",
    "configure_tracing",
    "get_current_trace_id",
    "get_exported_spans",
    "get_logger",
    "get_tracer",
    "log_tool_intent",
    "log_tool_outcome",
    "redact_payload",
    "redact_text",
]
