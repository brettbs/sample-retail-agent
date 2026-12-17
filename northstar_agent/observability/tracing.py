"""OpenTelemetry distributed tracing setup for Northstar Retail Ops Agent.

Supports local ``InMemorySpanExporter`` (for deterministic tests), optional
``ConsoleSpanExporter``, OTLP HTTP export when ``OTEL_EXPORTER_OTLP_ENDPOINT``
is configured, and Google Cloud Trace when ``GCP_PROJECT_ID`` is set and
``enable_cloud_trace=True``.
"""

from __future__ import annotations

import logging
import os
from typing import List, Optional

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import ReadableSpan, TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.sdk.trace.export.in_memory_span_exporter import (
    InMemorySpanExporter,
)

logger = logging.getLogger(__name__)

_TRACER_PROVIDER: Optional[TracerProvider] = None
_IN_MEMORY_EXPORTER: Optional[InMemorySpanExporter] = None


def configure_tracing(
    service_name: str = "northstar-retail-agent",
    *,
    enable_console: bool = False,
    enable_cloud_trace: bool = False,
    in_memory: bool = True,
) -> TracerProvider:
    """Configure and register an OpenTelemetry ``TracerProvider``.

    Args:
        service_name: Service name attribute for the OTel ``Resource``.
        enable_console: Attach ``ConsoleSpanExporter`` for local stdout inspection.
        enable_cloud_trace: Attach Google Cloud Trace exporter when
            ``GCP_PROJECT_ID`` is configured in the environment.
        in_memory: Attach ``InMemorySpanExporter`` for deterministic span inspection.

    Returns:
        The configured ``TracerProvider`` instance.
    """
    global _TRACER_PROVIDER, _IN_MEMORY_EXPORTER

    resolved_service_name = (
        service_name.strip()
        if service_name and service_name.strip()
        else os.getenv("OTEL_SERVICE_NAME", "northstar-retail-agent").strip()
        or "northstar-retail-agent"
    )

    resource = Resource(attributes={"service.name": resolved_service_name})
    provider = TracerProvider(resource=resource)

    if in_memory:
        exporter = InMemorySpanExporter()
        provider.add_span_processor(SimpleSpanProcessor(exporter))
        _IN_MEMORY_EXPORTER = exporter
    else:
        _IN_MEMORY_EXPORTER = None

    if enable_console:
        provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    otlp_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT", "").strip()
    if otlp_endpoint:
        try:
            from opentelemetry.exporter.otlp.proto.http.trace_exporter import (
                OTLPSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(OTLPSpanExporter(endpoint=otlp_endpoint))
            )
        except Exception as exc:
            logger.warning(
                "Could not enable OTLP HTTP exporter (%s); continuing without OTLP.",
                type(exc).__name__,
            )

    gcp_project_id = os.getenv("GCP_PROJECT_ID", "").strip()
    if enable_cloud_trace and gcp_project_id:
        try:
            from opentelemetry.exporter.cloud_trace import (
                CloudTraceSpanExporter,
            )

            provider.add_span_processor(
                BatchSpanProcessor(CloudTraceSpanExporter(project_id=gcp_project_id))
            )
        except Exception as exc:
            logger.warning(
                "Could not enable Cloud Trace exporter (%s); continuing locally.",
                type(exc).__name__,
            )

    _TRACER_PROVIDER = provider
    trace.set_tracer_provider(provider)
    return provider


def get_tracer(name: str = "northstar_agent") -> trace.Tracer:
    """Return an OpenTelemetry tracer bound to the active provider."""
    if _TRACER_PROVIDER is not None:
        return _TRACER_PROVIDER.get_tracer(name)
    return trace.get_tracer(name)


def get_current_trace_id() -> str:
    """Return the active 32-hex-character trace ID, or ``""`` if no span is active."""
    span = trace.get_current_span()
    if span is None:
        return ""
    ctx = span.get_span_context()
    if ctx is None or not ctx.is_valid or ctx.trace_id == 0:
        return ""
    return format(ctx.trace_id, "032x")


def get_exported_spans() -> List[ReadableSpan]:
    """Return all finished spans captured by the in-memory exporter."""
    if _IN_MEMORY_EXPORTER is None:
        return []
    return list(_IN_MEMORY_EXPORTER.get_finished_spans())


def clear_exported_spans() -> None:
    """Clear all spans currently stored in the in-memory exporter."""
    if _IN_MEMORY_EXPORTER is not None:
        _IN_MEMORY_EXPORTER.clear()
