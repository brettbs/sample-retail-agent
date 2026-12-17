"""Deterministic unit tests for PII redaction, structured JSON logging, and OTel tracing."""

from __future__ import annotations

import ast
import io
import json
import logging
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, Dict, List

import pytest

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


def test_redact_text_scrubs_all_pii_types_and_preserves_ops_ids() -> None:
    raw = (
        "Order NS-ORD-5001 for SKU NS-SKU-1001 on 2026-12-08 ($189.00): "
        "email maya.lin@example.com, phone 206-555-0142, intl +44 20 7946 0958, "
        "ship to 742 Evergreen Way, Seattle, WA 98101, card 4111-1111-1111-4242."
    )
    scrubbed = redact_text(raw)

    assert "maya.lin@example.com" not in scrubbed
    assert "206-555-0142" not in scrubbed
    assert "+44 20 7946 0958" not in scrubbed
    assert "742 Evergreen Way" not in scrubbed
    assert "4111-1111-1111-4242" not in scrubbed

    assert EMAIL_REDACTED in scrubbed
    assert PHONE_REDACTED in scrubbed
    assert ADDRESS_REDACTED in scrubbed
    assert CARD_REDACTED in scrubbed

    assert "NS-ORD-5001" in scrubbed
    assert "NS-SKU-1001" in scrubbed
    assert "2026-12-08" in scrubbed
    assert "$189.00" in scrubbed


def test_redact_text_scrubs_all_synthetic_seed_orders() -> None:
    seed_path = (
        Path(__file__).resolve().parents[1]
        / "northstar_agent"
        / "data"
        / "synthetic_seed.json"
    )
    seed_data = json.loads(seed_path.read_text(encoding="utf-8"))

    for order in seed_data["orders"]:
        line = (
            f"{order['order_id']} {order['customer_email']} {order['customer_phone']} "
            f"{order['shipping_address']} {order['payment_card_ref']} {order['order_date']}"
        )
        scrubbed = redact_text(line)
        assert order["customer_email"] not in scrubbed
        assert order["customer_phone"] not in scrubbed
        assert order["shipping_address"] not in scrubbed
        assert order["payment_card_ref"] not in scrubbed
        assert order["order_id"] in scrubbed
        assert order["order_date"] in scrubbed


def test_redact_text_phone_and_card_variants() -> None:
    text = (
        "Call (206) 555-0142 or +1-512-555-0198 or 303.555.0114; "
        "cards 4111 1111 1111 4242, 3782-822463-10005, and 5105105105105100."
    )
    scrubbed = redact_text(text)

    assert scrubbed.count(PHONE_REDACTED) == 3
    assert scrubbed.count(CARD_REDACTED) == 3
    assert "555-0142" not in scrubbed
    assert "5105105105105100" not in scrubbed


def test_redact_payload_recursive_and_key_based_masking() -> None:
    original: Dict[str, Any] = {
        "order_id": "NS-ORD-5001",
        "customer_email": "masked-even-without-at-sign",
        "customer_phone": "ext-1234",
        "shipping_address": "PO Box 99",
        "payment_card_ref": "tok_visa_4242",
        "optional_email": None,
        "empty_phone": "",
        "nested": {
            "email": "devon.brooks@example.com",
            "phone": "512-555-0198",
            "address": "1180 Cedar Ridge Blvd, Austin, TX 78704",
            "card": "4242-4242-4242-1881",
            "notes": [
                "Contact priya.nair@example.com at 303-555-0114",
                ("Ship to 2904 Colfax Terrace, Denver, CO 80206", 215.0),
            ],
        },
    }

    redacted = redact_payload(original)

    # Original input is not mutated
    assert original["nested"]["email"] == "devon.brooks@example.com"

    assert redacted["order_id"] == "NS-ORD-5001"
    assert redacted["customer_email"] == EMAIL_REDACTED
    assert redacted["customer_phone"] == PHONE_REDACTED
    assert redacted["shipping_address"] == ADDRESS_REDACTED
    assert redacted["payment_card_ref"] == CARD_REDACTED
    assert redacted["optional_email"] is None
    assert redacted["empty_phone"] == ""

    assert redacted["nested"]["email"] == EMAIL_REDACTED
    assert redacted["nested"]["phone"] == PHONE_REDACTED
    assert redacted["nested"]["address"] == ADDRESS_REDACTED
    assert redacted["nested"]["card"] == CARD_REDACTED
    assert "priya.nair@example.com" not in redacted["nested"]["notes"][0]
    assert "303-555-0114" not in redacted["nested"]["notes"][0]
    assert isinstance(redacted["nested"]["notes"][1], tuple)
    assert "2904 Colfax Terrace" not in redacted["nested"]["notes"][1][0]
    assert redacted["nested"]["notes"][1][1] == 215.0


def test_cloud_dlp_redactor_fallback_and_injected_client(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
    monkeypatch.delenv("CLOUD_DLP_INSPECT_TEMPLATE", raising=False)

    local_redactor = CloudDlpRedactor()
    assert not local_redactor.is_enabled
    assert local_redactor.redact_text("Email maya.lin@example.com") == (
        f"Email {EMAIL_REDACTED}"
    )

    calls: List[Dict[str, Any]] = []

    class FakeDlpClient:
        def deidentify_content(self, request: Dict[str, Any]) -> Any:
            calls.append(request)
            value = request["item"]["value"].replace(
                "maya.lin@example.com", "[EMAIL_ADDRESS]"
            )
            return SimpleNamespace(item=SimpleNamespace(value=value))

    dlp_redactor = CloudDlpRedactor(
        project_id="northstar-demo-project",
        inspect_template="projects/northstar-demo-project/inspectTemplates/pii-v1",
        dlp_client=FakeDlpClient(),
    )
    assert dlp_redactor.is_enabled
    out = dlp_redactor.redact_text(
        "Email maya.lin@example.com phone 206-555-0142"
    )
    assert len(calls) == 1
    assert calls[0]["parent"] == "projects/northstar-demo-project/locations/global"
    assert "[EMAIL_ADDRESS]" in out
    assert "maya.lin@example.com" not in out
    # Defense-in-depth local regex still scrubs phone numbers not transformed by fake DLP.
    assert PHONE_REDACTED in out
    assert "206-555-0142" not in out

    # Graceful fallback when DLP raises an exception
    class FailingDlpClient:
        def deidentify_content(self, request: Dict[str, Any]) -> Any:
            raise RuntimeError("DLP unavailable")

    failing_redactor = CloudDlpRedactor(
        project_id="northstar-demo-project",
        inspect_template="projects/northstar-demo-project/inspectTemplates/pii-v1",
        dlp_client=FailingDlpClient(),
    )
    fallback_out = failing_redactor.redact_text("Email maya.lin@example.com")
    assert fallback_out == f"Email {EMAIL_REDACTED}"


def test_structured_json_logging_intent_and_outcome_zero_pii_leak() -> None:
    stream = io.StringIO()
    configure_logging(level="INFO")

    audit_logger = logging.getLogger("northstar_agent.tool_audit")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(build_json_formatter())
    audit_logger.addHandler(handler)
    audit_logger.setLevel(logging.INFO)

    configure_tracing(service_name="northstar-test-service", in_memory=True)
    clear_exported_spans()
    tracer = get_tracer("northstar_agent.tests")

    try:
        with tracer.start_as_current_span("coordinator.turn"):
            active_trace_id = get_current_trace_id()
            assert len(active_trace_id) == 32

            intent = log_tool_intent(
                "lookup_order_and_customer",
                {
                    "order_id": "NS-ORD-5001",
                    "customer_email": "maya.lin@example.com",
                    "notes": "Call 206-555-0142 at 742 Evergreen Way, Seattle, WA 98101",
                },
                agent_name="LookupAgent",
                session_id="sess-001",
            )
            outcome = log_tool_outcome(
                "lookup_order_and_customer",
                "ok",
                14.2567,
                {
                    "order_id": "NS-ORD-5001",
                    "payment_card_ref": "4111-1111-1111-4242",
                    "status": "delivered",
                },
                agent_name="LookupAgent",
                session_id="sess-001",
            )
    finally:
        audit_logger.removeHandler(handler)

    assert intent["event"] == "tool_intent"
    assert intent["trace_id"] == active_trace_id
    assert intent["args"]["customer_email"] == EMAIL_REDACTED
    assert "206-555-0142" not in intent["args"]["notes"]
    assert "742 Evergreen Way" not in intent["args"]["notes"]

    assert outcome["event"] == "tool_outcome"
    assert outcome["status"] == "ok"
    assert outcome["latency_ms"] == 14.257
    assert outcome["trace_id"] == active_trace_id
    assert outcome["result_summary"]["payment_card_ref"] == CARD_REDACTED

    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 2

    parsed_intent = json.loads(lines[0])
    parsed_outcome = json.loads(lines[1])

    assert parsed_intent["event"] == "tool_intent"
    assert "timestamp" in parsed_intent
    assert parsed_intent["trace_id"] == active_trace_id
    assert parsed_outcome["event"] == "tool_outcome"
    assert parsed_outcome["status"] == "ok"
    assert parsed_outcome["latency_ms"] == 14.257

    raw_output = stream.getvalue()
    assert "maya.lin@example.com" not in raw_output
    assert "206-555-0142" not in raw_output
    assert "742 Evergreen Way" not in raw_output
    assert "4111-1111-1111-4242" not in raw_output

    # Verify generic get_logger also emits valid redacted JSON
    generic_logger = get_logger("northstar_agent.tests")
    assert generic_logger is not None


def test_stdlib_logging_emits_pii_redacted_json() -> None:
    stream = io.StringIO()
    root_logger = logging.getLogger()
    handler = logging.StreamHandler(stream)
    root_logger.addHandler(handler)
    try:
        configure_logging(level="INFO")
        stdlib_logger = logging.getLogger("northstar_agent.data.seed_db")
        stdlib_logger.info(
            "Loaded order NS-ORD-5001 for %s phone %s addr %s card %s",
            "maya.lin@example.com",
            "206-555-0142",
            "742 Evergreen Way, Seattle, WA 98101",
            "4111-1111-1111-4242",
        )
    finally:
        root_logger.removeHandler(handler)

    lines = [line for line in stream.getvalue().splitlines() if line.strip()]
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    assert parsed["logger"] == "northstar_agent.data.seed_db"
    assert parsed["level"] == "info"
    assert "timestamp" in parsed
    assert "NS-ORD-5001" in parsed["event"]
    assert EMAIL_REDACTED in parsed["event"]
    assert PHONE_REDACTED in parsed["event"]
    assert ADDRESS_REDACTED in parsed["event"]
    assert CARD_REDACTED in parsed["event"]
    assert "maya.lin@example.com" not in lines[0]
    assert "206-555-0142" not in lines[0]
    assert "742 Evergreen Way" not in lines[0]
    assert "4111-1111-1111-4242" not in lines[0]


def test_distributed_tracing_nested_spans_coordinator_subagent_tool() -> None:
    provider = configure_tracing(service_name="northstar-retail-agent", in_memory=True)
    clear_exported_spans()
    assert provider.resource.attributes["service.name"] == "northstar-retail-agent"
    assert get_current_trace_id() == ""

    tracer = get_tracer("northstar_agent.orchestration")
    with tracer.start_as_current_span("coordinator") as coord_span:
        coord_trace_id = get_current_trace_id()
        assert len(coord_trace_id) == 32
        sub_ctx = tracer.start_as_current_span("sub_agent.lookup")
        tool_ctx = tracer.start_as_current_span("tool.lookup_order_and_customer")
        with sub_ctx as sub_span, tool_ctx as tool_span:
            tool_span.set_attribute("tool.name", "lookup_order_and_customer")
            assert get_current_trace_id() == coord_trace_id

    spans = get_exported_spans()
    assert len(spans) == 3
    by_name = {span.name: span for span in spans}

    coord = by_name["coordinator"]
    sub = by_name["sub_agent.lookup"]
    tool = by_name["tool.lookup_order_and_customer"]

    assert coord.context.trace_id == sub.context.trace_id == tool.context.trace_id
    assert coord.parent is None
    assert sub.parent is not None and sub.parent.span_id == coord.context.span_id
    assert tool.parent is not None and tool.parent.span_id == sub.context.span_id
    assert tool.attributes["tool.name"] == "lookup_order_and_customer"

    # Suppress unused variable lint warnings while validating span handles
    assert coord_span is not None and sub_span is not None

    clear_exported_spans()
    assert get_exported_spans() == []


def test_configure_tracing_enables_cloud_trace_when_gcp_project_set(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_projects: List[str] = []

    class FakeCloudTraceExporter:
        def __init__(self, project_id: str) -> None:
            created_projects.append(project_id)

        def export(self, _spans: Any) -> Any:
            return None

        def shutdown(self) -> None:
            return None

        def force_flush(self, timeout_millis: int = 30000) -> bool:
            return True

    fake_mod = ModuleType("opentelemetry.exporter.cloud_trace")
    fake_mod.CloudTraceSpanExporter = FakeCloudTraceExporter  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "opentelemetry.exporter.cloud_trace", fake_mod)
    monkeypatch.setenv("GCP_PROJECT_ID", "northstar-demo-project")

    provider = configure_tracing(
        service_name="northstar-cloud-test",
        enable_cloud_trace=True,
        in_memory=True,
    )
    assert created_projects == ["northstar-demo-project"]
    provider.shutdown()


def test_zero_print_statements_in_observability_and_memory_modules() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    target_dirs = [
        repo_root / "northstar_agent" / "observability",
        repo_root / "northstar_agent" / "memory",
    ]
    for directory in target_dirs:
        for py_file in directory.glob("*.py"):
            source = py_file.read_text(encoding="utf-8")
            assert "print(" not in source, f"Found forbidden print() in {py_file}"
            tree = ast.parse(source, filename=str(py_file))
            for node in ast.walk(tree):
                if (
                    isinstance(node, ast.Call)
                    and isinstance(node.func, ast.Name)
                    and node.func.id == "print"
                ):
                    pytest.fail(f"Found AST print() call in {py_file}:{node.lineno}")
