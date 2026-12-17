"""Structured JSON logging and Intent-vs-Outcome helpers for Northstar Retail.

Uses ``structlog`` with ISO-8601 UTC timestamps, automatic PII redaction across
all log event fields, and JSON rendering without raw stdout print statements.
"""

from __future__ import annotations

import logging
import sys
from datetime import datetime, timezone
from typing import Any, Dict, List, MutableMapping

import structlog

from northstar_agent.observability.pii import redact_payload
from northstar_agent.observability.tracing import get_current_trace_id

_CONFIGURED = False


def _pii_scrub_processor(
    _logger: Any,
    _method_name: str,
    event_dict: MutableMapping[str, Any],
) -> MutableMapping[str, Any]:
    """Structlog processor that recursively scrubs PII from all event fields."""
    return redact_payload(dict(event_dict))


def _shared_processors() -> List[Any]:
    """Return processors shared between ``structlog`` and stdlib log records."""
    return [
        structlog.contextvars.merge_contextvars,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso", utc=True),
        _pii_scrub_processor,
        structlog.processors.StackInfoRenderer(),
        structlog.processors.format_exc_info,
    ]


def build_json_formatter() -> structlog.stdlib.ProcessorFormatter:
    """Build a ``ProcessorFormatter`` rendering both structlog and stdlib logs as JSON."""
    return structlog.stdlib.ProcessorFormatter(
        foreign_pre_chain=_shared_processors(),
        processors=[
            structlog.stdlib.ProcessorFormatter.remove_processors_meta,
            structlog.processors.JSONRenderer(),
        ],
    )


def configure_logging(level: str = "INFO") -> None:
    """Configure ``structlog`` and stdlib logging to emit structured JSON logs.

    Attaches ``structlog.stdlib.ProcessorFormatter`` to root logger handlers so
    both ``structlog`` loggers and stdlib ``logging.getLogger(__name__)`` calls
    produce valid PII-redacted JSON lines.

    Args:
        level: Standard Python log level name (e.g. ``"INFO"``, ``"DEBUG"``).
    """
    global _CONFIGURED

    numeric_level = getattr(logging, level.upper(), logging.INFO)
    formatter = build_json_formatter()

    root_logger = logging.getLogger()
    root_logger.setLevel(numeric_level)

    if not root_logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(formatter)
        root_logger.addHandler(handler)
    else:
        for handler in root_logger.handlers:
            handler.setFormatter(formatter)

    structlog.configure(
        processors=[
            *_shared_processors(),
            structlog.stdlib.ProcessorFormatter.wrap_for_formatter,
        ],
        wrapper_class=structlog.stdlib.BoundLogger,
        logger_factory=structlog.stdlib.LoggerFactory(),
        cache_logger_on_first_use=False,
    )
    _CONFIGURED = True


def get_logger(name: str = "northstar_agent") -> Any:
    """Return a configured ``structlog`` JSON logger for ``name``."""
    if not _CONFIGURED:
        configure_logging()
    return structlog.get_logger(name)


def log_tool_intent(
    tool_name: str,
    args: Dict[str, Any],
    *,
    agent_name: str = "",
    session_id: str = "",
    trace_id: str = "",
) -> Dict[str, Any]:
    """Emit a structured ``tool_intent`` JSON log with PII-redacted arguments.

    Args:
        tool_name: Name of the tool about to be invoked.
        args: Raw tool arguments dictionary (scrubbed prior to logging).
        agent_name: Optional ADK agent name initiating the call.
        session_id: Optional session identifier.
        trace_id: Optional OpenTelemetry trace ID (auto-populated if active).

    Returns:
        The redacted structured event dictionary emitted to the logger.
    """
    sanitized_args = redact_payload(args)
    resolved_trace_id = trace_id or get_current_trace_id()
    timestamp = datetime.now(timezone.utc).isoformat()

    event_payload: Dict[str, Any] = {
        "event": "tool_intent",
        "tool_name": tool_name,
        "args": sanitized_args,
        "agent_name": agent_name,
        "session_id": session_id,
        "trace_id": resolved_trace_id,
        "timestamp": timestamp,
    }

    log = get_logger("northstar_agent.tool_audit")
    log.info(
        "tool_intent",
        tool_name=tool_name,
        args=sanitized_args,
        agent_name=agent_name,
        session_id=session_id,
        trace_id=resolved_trace_id,
    )
    return event_payload


def log_tool_outcome(
    tool_name: str,
    status: str,
    latency_ms: float,
    result_summary: Any,
    *,
    agent_name: str = "",
    session_id: str = "",
    trace_id: str = "",
) -> Dict[str, Any]:
    """Emit a structured ``tool_outcome`` JSON log with PII-redacted result data.

    Args:
        tool_name: Name of the tool that completed execution.
        status: Outcome status (e.g. ``"ok"``, ``"error"``, ``"pending_approval"``).
        latency_ms: Execution duration in milliseconds.
        result_summary: Summary payload or message returned by the tool.
        agent_name: Optional ADK agent name that executed the tool.
        session_id: Optional session identifier.
        trace_id: Optional OpenTelemetry trace ID (auto-populated if active).

    Returns:
        The redacted structured event dictionary emitted to the logger.
    """
    sanitized_summary = redact_payload(result_summary)
    resolved_trace_id = trace_id or get_current_trace_id()
    rounded_latency = round(float(latency_ms), 3)
    timestamp = datetime.now(timezone.utc).isoformat()

    event_payload: Dict[str, Any] = {
        "event": "tool_outcome",
        "tool_name": tool_name,
        "status": status,
        "latency_ms": rounded_latency,
        "result_summary": sanitized_summary,
        "agent_name": agent_name,
        "session_id": session_id,
        "trace_id": resolved_trace_id,
        "timestamp": timestamp,
    }

    log = get_logger("northstar_agent.tool_audit")
    log.info(
        "tool_outcome",
        tool_name=tool_name,
        status=status,
        latency_ms=rounded_latency,
        result_summary=sanitized_summary,
        agent_name=agent_name,
        session_id=session_id,
        trace_id=resolved_trace_id,
    )
    return event_payload
