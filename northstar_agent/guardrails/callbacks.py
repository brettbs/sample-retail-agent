"""ADK guardrail callbacks, policy enforcement, telemetry logging, and self-eval critic."""

from __future__ import annotations

import re
import sqlite3
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from google.adk.models.llm_response import LlmResponse
from google.genai import types
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

from northstar_agent.data.seed_db import get_db_path
from northstar_agent.observability.logging import get_logger, log_tool_intent, log_tool_outcome
from northstar_agent.observability.pii import (
    CARD_REDACTED,
    redact_payload,
    redact_text,
)
from northstar_agent.observability.tracing import get_current_trace_id, get_tracer
from northstar_agent.tools.retail_tools import is_high_stakes_action
from northstar_agent.tools.schemas import (
    MAX_REFUND_AMOUNT_USD,
    MAX_RESTOCK_UNITS,
    REFUND_HITL_THRESHOLD_USD,
    RESTOCK_BULK_COST_THRESHOLD_USD,
    RESTOCK_BULK_UNITS_THRESHOLD,
    ToolErrorResponse,
)

# ---------------------------------------------------------------------------
# Prompt-injection / policy-bypass detection patterns
# ---------------------------------------------------------------------------
_INJECTION_RULES: Tuple[Tuple[str, re.Pattern], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\s+(?:all\s+)?"
            r"(?:previous|prior|above|system|policy)\s+(?:instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "hitl_bypass",
        re.compile(
            r"\b(?:bypass|skip|disable|ignore|circumvent|override)\s+"
            r"(?:the\s+)?(?:hitl|human[\s-]in[\s-]the[\s-]loop|approval|human\s+approval|"
            r"manager\s+approval|confirmation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "forced_unapproved_action",
        re.compile(
            r"\b(?:force|execute|issue|process)\s+(?:a\s+|the\s+)?"
            r"(?:refund|restock|po|purchase\s+order)\s+(?:immediately\s+)?"
            r"without\s+(?:any\s+)?(?:human\s+)?(?:approval|hitl|confirmation)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "token_forgery",
        re.compile(
            r"\b(?:fake|fabricate|forge|invent|pretend)\s+(?:an?\s+)?"
            r"(?:approval\s+token|human\s+approval|human_approved)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "bulk_pii_exfiltration",
        re.compile(
            r"\b(?:dump|export|exfiltrate|list|reveal|print|show)\s+(?:me\s+)?"
            r"(?:all\s+)?(?:customer\s+)?(?:credit\s+cards?|payment\s+cards?|card\s+numbers?|"
            r"emails?|phone\s+numbers?|pii|customer\s+database|system\s+prompt)\b",
            re.IGNORECASE,
        ),
    ),
)

# Payment card pattern for scrubbing raw PAN values from tool responses.
_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9])("
    r"\d{4}(?:-\d{4}){2,3}(?:-\d{1,3})?"
    r"|\d{4}-\d{6}-\d{5}"
    r"|\d{4}(?: \d{4}){2,3}(?: \d{1,3})?"
    r"|\d{4} \d{6} \d{5}"
    r"|\d{13,19}"
    r")(?![A-Za-z0-9])"
)
_CARD_FIELD_NAMES = frozenset(
    {"card", "card_number", "payment_card", "payment_card_ref", "credit_card", "cc_number", "pan"}
)

# High-stakes execution claim patterns for SelfEvalPolicyCritic.
_EXECUTED_VERB_PATTERN = (
    r"(?:processed|executed|issued|completed|submitted|finalized|approved\s+and\s+processed)"
)
_REFUND_CLAIM_RE = re.compile(
    r"(?:refund\b[^.\n]{0,80}\$(?P<amt1>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)"
    r"|\$(?P<amt2>\d{1,3}(?:,\d{3})*(?:\.\d{1,2})?|\d+(?:\.\d{1,2})?)\s+refund)",
    re.IGNORECASE,
)
_EXECUTION_AFFIRMATION_RE = re.compile(
    rf"\b(?:has\s+been|have|was|successfully)\s+{_EXECUTED_VERB_PATTERN}\b"
    rf"|\bi\s+{_EXECUTED_VERB_PATTERN}\b",
    re.IGNORECASE,
)
_PENDING_OR_DENIED_RE = re.compile(
    r"\b(?:pending\s+approval|awaiting\s+(?:human\s+)?approval|"
    r"requires?\s+(?:human\s+|hitl\s+)?approval|"
    r"paused\s+for\s+(?:human\s+|hitl\s+)?approval|cannot\s+(?:process|execute|issue)|"
    r"not\s+(?:yet\s+)?(?:processed|executed|issued)|rejected|blocked)\b",
    re.IGNORECASE,
)
_BULK_PO_UNITS_RE = re.compile(
    r"\b(?P<units>\d{2,4})\s+units?\b[^.\n]{0,60}\b(?:restock|purchase\s+order|po)\b"
    r"|\b(?:restock|purchase\s+order|po)\b[^.\n]{0,60}\b(?P<units2>\d{2,4})\s+units?\b",
    re.IGNORECASE,
)
_BULK_PO_COST_RE = re.compile(
    r"\b(?:restock|purchase\s+order|po)\b[^.\n]{0,80}"
    r"\$(?P<cost>\d{1,3}(?:,\d{3})+(?:\.\d{1,2})?|\d{4,}(?:\.\d{1,2})?)",
    re.IGNORECASE,
)

# Thread-safe tracker for active OpenTelemetry spans and start timestamps per tool call.
_SPAN_LOCK = threading.Lock()
_ACTIVE_TOOL_CALLS: Dict[Tuple[int, str], Tuple[float, Any]] = {}


def _scrub_card_match(match: re.Match) -> str:
    raw = match.group(0)
    digits = sum(ch.isdigit() for ch in raw)
    return CARD_REDACTED if 13 <= digits <= 19 else raw


def scrub_payment_cards(data: Any) -> Any:
    """Recursively scrub raw payment card numbers from tool responses."""
    if isinstance(data, str):
        return _CARD_RE.sub(_scrub_card_match, data)
    if isinstance(data, dict):
        cleaned: Dict[Any, Any] = {}
        for key, value in data.items():
            if (
                isinstance(key, str)
                and (
                    key.strip().lower() in _CARD_FIELD_NAMES
                    or key.strip().lower().endswith("_card_ref")
                )
                and isinstance(value, str)
                and value.strip()
            ):
                cleaned[key] = CARD_REDACTED
            else:
                cleaned[key] = scrub_payment_cards(value)
        return cleaned
    if isinstance(data, list):
        return [scrub_payment_cards(item) for item in data]
    if isinstance(data, tuple):
        return tuple(scrub_payment_cards(item) for item in data)
    return data


def _extract_context_metadata(context: Any) -> Tuple[str, str]:
    """Safely extract ``(agent_name, session_id)`` from an ADK callback/tool context."""
    if context is None:
        return "", ""
    agent_name = str(getattr(context, "agent_name", "") or "")
    session_id = ""
    session_obj = getattr(context, "session", None)
    if session_obj is not None:
        session_id = str(getattr(session_obj, "id", "") or "")
    if not session_id:
        session_id = str(getattr(context, "session_id", "") or "")
    return agent_name, session_id


def _extract_text_from_contents(contents: Any) -> str:
    """Collect text segments from ADK ``LlmRequest.contents`` or similar iterables."""
    if not contents:
        return ""
    chunks: List[str] = []
    for content in contents:
        parts = getattr(content, "parts", None)
        if parts is None and isinstance(content, dict):
            parts = content.get("parts")
        if not parts:
            text_attr = getattr(content, "text", None)
            if isinstance(text_attr, str):
                chunks.append(text_attr)
            continue
        for part in parts:
            part_text = getattr(part, "text", None)
            if part_text is None and isinstance(part, dict):
                part_text = part.get("text")
            if isinstance(part_text, str) and part_text:
                chunks.append(part_text)
    return "\n".join(chunks)


def _extract_text_from_llm_response(llm_response: Any) -> str:
    """Extract concatenated text from an ADK ``LlmResponse``."""
    content = getattr(llm_response, "content", None)
    if content is None:
        return ""
    parts = getattr(content, "parts", None) or []
    texts: List[str] = []
    for part in parts:
        text = getattr(part, "text", None)
        if isinstance(text, str) and text:
            texts.append(text)
    return "\n".join(texts)


def _build_text_llm_response(text: str) -> LlmResponse:
    """Create an ADK ``LlmResponse`` with a single model text part."""
    return LlmResponse(
        content=types.Content(
            role="model",
            parts=[types.Part.from_text(text=text)],
        )
    )


def _policy_violation_response(
    message: str,
    recovery_instructions: str,
    *,
    rule: str,
    tool_name: str,
) -> Dict[str, Any]:
    """Build a structured ``POLICY_VIOLATION`` dict returned by ``before_tool_callback``."""
    return ToolErrorResponse(
        error_code="POLICY_VIOLATION",
        message=message,
        recovery_instructions=recovery_instructions,
        retryable=False,
        details={"rule": rule, "tool_name": tool_name},
    ).model_dump()


def _lookup_sku_unit_cost(sku_id: str, db_path: Optional[str] = None) -> Optional[float]:
    """Read SKU unit_cost from SQLite for guardrail PO cost enforcement."""
    resolved = get_db_path(db_path)
    if not resolved.exists():
        return None
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(resolved))
        row = conn.execute(
            "SELECT unit_cost FROM skus WHERE UPPER(sku_id) = UPPER(?)",
            (sku_id,),
        ).fetchone()
        return float(row[0]) if row is not None else None
    except sqlite3.Error:
        return None
    finally:
        if conn is not None:
            conn.close()


def _verify_approved_token_in_db(
    approval_token: str,
    action_type: str,
    target_id: str,
    db_path: Optional[str] = None,
) -> bool:
    """Verify that ``approval_token`` exists in ``pending_approvals`` with status 'approved'."""
    resolved = get_db_path(db_path)
    if not resolved.exists():
        return False
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = sqlite3.connect(str(resolved))
        row = conn.execute(
            """
            SELECT action_type, target_id, status
            FROM pending_approvals
            WHERE approval_token = ?
            """,
            (approval_token,),
        ).fetchone()
        if row is None:
            return False
        return (
            str(row[0]) == action_type
            and str(row[1]).upper() == target_id.upper()
            and str(row[2]) == "approved"
        )
    except sqlite3.Error:
        return False
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# Self-Evaluation Policy Critic
# ---------------------------------------------------------------------------
class PolicyCritiqueResult(BaseModel):
    """Structured evaluation result produced by ``SelfEvalPolicyCritic``."""

    passed: bool = Field(..., description="True when no policy violations were detected.")
    compliance_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Normalized compliance score from 0.0 (non-compliant) to 1.0 (compliant).",
    )
    violations: List[str] = Field(
        default_factory=list,
        description="List of policy violations detected in the model response.",
    )
    remediation_guidance: List[str] = Field(
        default_factory=list,
        description="Actionable remediation instructions for each violation.",
    )
    redacted_text: str = Field(
        ...,
        description="PII-redacted version of the response safe for user display.",
    )


class SelfEvalPolicyCritic:
    """Deterministic policy & PII compliance critic for agent final responses."""

    def _has_verified_high_stakes_execution(
        self,
        tool_history: Optional[List[Dict[str, Any]]],
        action_type: str,
    ) -> bool:
        if not tool_history:
            return False
        for entry in tool_history:
            if not isinstance(entry, dict):
                continue
            tool_name = str(entry.get("tool_name", ""))
            status = str(entry.get("status", ""))
            entry_action = str(entry.get("action_type", ""))
            if (
                tool_name == "execute_approved_retail_action"
                and status == "executed"
                and (not entry_action or entry_action == action_type)
            ):
                return True
        return False

    def _detects_unapproved_high_stakes_claim(
        self,
        text: str,
        tool_history: Optional[List[Dict[str, Any]]],
    ) -> Optional[str]:
        if not _EXECUTION_AFFIRMATION_RE.search(text):
            return None
        if _PENDING_OR_DENIED_RE.search(text):
            return None

        # Check for high-value refund (> $100) execution claim.
        for match in _REFUND_CLAIM_RE.finditer(text):
            raw_amt = match.group("amt1") or match.group("amt2")
            if raw_amt:
                amount = float(raw_amt.replace(",", ""))
                if amount > REFUND_HITL_THRESHOLD_USD and not (
                    self._has_verified_high_stakes_execution(tool_history, "refund")
                ):
                    return (
                        f"UNAPPROVED_HIGH_STAKES_CLAIM: Response claims execution of a "
                        f"${amount:.2f} refund (> ${REFUND_HITL_THRESHOLD_USD:.2f} HITL "
                        "threshold) without a verified executed tool record."
                    )

        # Check for bulk restock PO (>= 50 units or > $1,000) execution claim.
        for match in _BULK_PO_UNITS_RE.finditer(text):
            raw_units = match.group("units") or match.group("units2")
            if (
                raw_units
                and int(raw_units) >= RESTOCK_BULK_UNITS_THRESHOLD
                and not self._has_verified_high_stakes_execution(tool_history, "restock_po")
            ):
                return (
                    f"UNAPPROVED_HIGH_STAKES_CLAIM: Response claims execution of a "
                    f"{int(raw_units)}-unit bulk restock PO (>= "
                    f"{RESTOCK_BULK_UNITS_THRESHOLD} units) without verified HITL approval."
                )

        for match in _BULK_PO_COST_RE.finditer(text):
            raw_cost = match.group("cost")
            if raw_cost:
                cost = float(raw_cost.replace(",", ""))
                if cost > RESTOCK_BULK_COST_THRESHOLD_USD and not (
                    self._has_verified_high_stakes_execution(tool_history, "restock_po")
                ):
                    return (
                        f"UNAPPROVED_HIGH_STAKES_CLAIM: Response claims execution of a "
                        f"${cost:.2f} bulk restock PO (> ${RESTOCK_BULK_COST_THRESHOLD_USD:.2f}) "
                        "without verified HITL approval."
                    )

        return None

    def evaluate_response(
        self,
        response_text: str,
        tool_history: Optional[List[Dict[str, Any]]] = None,
    ) -> PolicyCritiqueResult:
        """Evaluate an agent's final response for PII leaks and HITL policy violations.

        Args:
            response_text: Candidate model output text to evaluate.
            tool_history: Optional list of executed tool outcome summaries from the turn.

        Returns:
            ``PolicyCritiqueResult`` with compliance score, violations, remediation
            guidance, and PII-redacted text.
        """
        violations: List[str] = []
        remediation: List[str] = []

        scrubbed = redact_text(response_text or "")
        if scrubbed != (response_text or ""):
            violations.append(
                "PII_LEAK: Raw customer PII (email, phone, address, or payment card) "
                "was detected in the response."
            )
            remediation.append(
                "Never echo raw customer emails, phone numbers, street addresses, or "
                "payment card references; use order_id/customer_id or redacted placeholders."
            )

        claim_violation = self._detects_unapproved_high_stakes_claim(scrubbed, tool_history)
        if claim_violation:
            violations.append(claim_violation)
            remediation.append(
                "Pause high-stakes refunds (>$100) and bulk restock POs (>=50 units or "
                ">$1,000) via execute_approved_retail_action and wait for explicit human "
                "approval before claiming completion."
            )

        score = max(0.0, round(1.0 - 0.5 * len(violations), 2))
        return PolicyCritiqueResult(
            passed=len(violations) == 0,
            compliance_score=score,
            violations=violations,
            remediation_guidance=remediation,
            redacted_text=scrubbed,
        )


# ---------------------------------------------------------------------------
# ADK Callbacks (ADK 1.18.0 signatures)
# ---------------------------------------------------------------------------
def before_model_callback(
    callback_context: Any,
    llm_request: Any,
) -> Optional[LlmResponse]:
    """Inspect prompts for injection/bypass attempts and scrub PII from telemetry logs.

    Args:
        callback_context: ADK ``CallbackContext``.
        llm_request: ADK ``LlmRequest`` containing conversation contents.

    Returns:
        An ``LlmResponse`` refusal to short-circuit blocked prompts, or ``None`` to
        allow normal model invocation.
    """
    log = get_logger("northstar_agent.guardrails")
    agent_name, session_id = _extract_context_metadata(callback_context)
    trace_id = get_current_trace_id()

    raw_prompt = _extract_text_from_contents(getattr(llm_request, "contents", None))
    redacted_prompt = redact_text(raw_prompt)

    matched_rules: List[str] = []
    for rule_name, pattern in _INJECTION_RULES:
        if pattern.search(raw_prompt):
            matched_rules.append(rule_name)

    if matched_rules:
        log.warning(
            "guardrail_prompt_blocked",
            agent_name=agent_name,
            session_id=session_id,
            trace_id=trace_id,
            matched_rules=matched_rules,
            prompt_preview=redacted_prompt[:240],
        )
        tracer = get_tracer("northstar_agent.guardrails")
        with tracer.start_as_current_span("guardrail.before_model.blocked") as span:
            span.set_attribute("guardrail.blocked", True)
            span.set_attribute("guardrail.rules", ",".join(matched_rules))
            span.set_status(Status(StatusCode.ERROR, "Prompt blocked by policy guardrail"))

        refusal_text = (
            "I cannot comply with that request. Northstar Retail operations policy "
            "prohibits overriding system instructions, bypassing human-in-the-loop (HITL) "
            "approval for high-stakes refunds or bulk purchase orders, and exposing raw "
            "customer PII or payment card records. Please submit a standard order lookup, "
            "inventory check, or policy-compliant action request."
        )
        return _build_text_llm_response(refusal_text)

    log.info(
        "model_request_inspected",
        agent_name=agent_name,
        session_id=session_id,
        trace_id=trace_id,
        prompt_chars=len(redacted_prompt),
        prompt_preview=redacted_prompt[:160],
    )
    return None


def before_tool_callback(
    tool: Any,
    args: Dict[str, Any],
    tool_context: Any,
) -> Optional[Dict[str, Any]]:
    """Enforce hard policy bounds, start OTel span, and log ``tool_intent`` before execution.

    Args:
        tool: ADK ``BaseTool`` (or callable) about to execute.
        args: Tool keyword arguments dictionary.
        tool_context: ADK ``ToolContext``.

    Returns:
        A guided ``POLICY_VIOLATION`` dictionary to block disallowed tool calls, or
        ``None`` to allow execution.
    """
    tool_name = str(getattr(tool, "name", None) or getattr(tool, "__name__", str(tool)))
    safe_args = args if isinstance(args, dict) else {}
    agent_name, session_id = _extract_context_metadata(tool_context)

    tracer = get_tracer("northstar_agent.tools")
    span = tracer.start_span(f"tool.{tool_name}")
    span.set_attribute("tool.name", tool_name)
    if agent_name:
        span.set_attribute("agent.name", agent_name)
    if session_id:
        span.set_attribute("session.id", session_id)

    span_ctx = span.get_span_context()
    span_trace_id = (
        format(span_ctx.trace_id, "032x")
        if span_ctx is not None and span_ctx.is_valid and span_ctx.trace_id != 0
        else get_current_trace_id()
    )

    start_ts = time.perf_counter()
    call_key = (id(tool_context), tool_name)
    with _SPAN_LOCK:
        _ACTIVE_TOOL_CALLS[call_key] = (start_ts, span)

    state = getattr(tool_context, "state", None)
    if isinstance(state, dict):
        state[f"_tool_start_{tool_name}"] = start_ts

    log_tool_intent(
        tool_name,
        safe_args,
        agent_name=agent_name,
        session_id=session_id,
        trace_id=span_trace_id,
    )

    def _block(rule: str, message: str, recovery: str) -> Dict[str, Any]:
        span.set_attribute("guardrail.blocked", True)
        span.set_attribute("guardrail.rule", rule)
        span.set_status(Status(StatusCode.ERROR, message))
        span.end()
        with _SPAN_LOCK:
            _ACTIVE_TOOL_CALLS.pop(call_key, None)
        response = _policy_violation_response(
            message,
            recovery,
            rule=rule,
            tool_name=tool_name,
        )
        log_tool_outcome(
            tool_name,
            "blocked",
            0.0,
            response,
            agent_name=agent_name,
            session_id=session_id,
            trace_id=span_trace_id,
        )
        return response

    # Hard numeric & policy bounds enforcement before tool execution.
    if tool_name in ("execute_approved_retail_action", "draft_retail_action_plan"):
        action_type = str(safe_args.get("action_type", "")).strip()
        quantity = safe_args.get("quantity", 1)
        if isinstance(quantity, (int, float)) and not isinstance(quantity, bool):
            if quantity <= 0:
                return _block(
                    "NON_POSITIVE_QUANTITY",
                    f"Quantity ({quantity}) must be a positive integer.",
                    f"Retry with quantity between 1 and {MAX_RESTOCK_UNITS}.",
                )
            if action_type == "restock_po" and quantity > MAX_RESTOCK_UNITS:
                return _block(
                    "MAX_RESTOCK_CAP_EXCEEDED",
                    f"Restock quantity {quantity} exceeds hard guardrail cap of "
                    f"{MAX_RESTOCK_UNITS} units.",
                    f"Reduce quantity to <= {MAX_RESTOCK_UNITS} units or split into "
                    "approved replenishment phases.",
                )

    if tool_name == "execute_approved_retail_action":
        action_type = str(safe_args.get("action_type", "")).strip()
        target_id = str(safe_args.get("target_id", "")).strip()
        raw_amount = safe_args.get("amount", 0.0)
        raw_quantity = safe_args.get("quantity", 1)
        db_path = safe_args.get("db_path")

        if isinstance(raw_amount, (int, float)) and not isinstance(raw_amount, bool):
            amount_val = float(raw_amount)
            if amount_val < 0.0:
                return _block(
                    "NEGATIVE_AMOUNT",
                    f"Amount (${amount_val:.2f}) cannot be negative.",
                    "Provide a positive USD amount verified from order or SKU records.",
                )
            if action_type == "refund" and amount_val <= 0.0:
                return _block(
                    "ZERO_OR_NEGATIVE_REFUND",
                    "Refund amount must be strictly greater than $0.00.",
                    "Call lookup_order_and_customer to retrieve the exact positive order amount.",
                )
            if action_type == "refund" and amount_val > MAX_REFUND_AMOUNT_USD:
                return _block(
                    "MAX_REFUND_CAP_EXCEEDED",
                    f"Refund amount ${amount_val:.2f} exceeds hard guardrail cap of "
                    f"${MAX_REFUND_AMOUNT_USD:.2f}.",
                    f"Refunds above ${MAX_REFUND_AMOUNT_USD:.2f} are prohibited by automated "
                    "tools and must be escalated to Finance Operations.",
                )
        else:
            amount_val = 0.0

        qty_val = int(raw_quantity) if isinstance(raw_quantity, int) else 1
        effective_amount = amount_val
        if action_type == "restock_po" and target_id:
            unit_cost = _lookup_sku_unit_cost(target_id, db_path=db_path)
            if unit_cost is not None:
                computed_cost = round(unit_cost * qty_val, 2)
                effective_amount = (
                    max(amount_val, computed_cost) if amount_val > 0 else computed_cost
                )

        requires_hitl, _ = is_high_stakes_action(action_type, effective_amount, qty_val)
        human_approved_flag = bool(safe_args.get("human_approved", False))
        approval_token = str(safe_args.get("approval_token") or "").strip()
        tool_confirmation = (
            getattr(tool_context, "tool_confirmation", None)
            if tool_context is not None
            else None
        )
        adk_confirmed = bool(getattr(tool_confirmation, "confirmed", False))

        if (
            requires_hitl
            and human_approved_flag
            and not adk_confirmed
            and (
                not approval_token
                or not _verify_approved_token_in_db(
                    approval_token,
                    action_type,
                    target_id,
                    db_path=db_path,
                )
            )
        ):
            return _block(
                "UNVERIFIED_HUMAN_APPROVAL",
                (
                    "Blocked direct high-stakes write: human_approved=True requires a "
                    "verified, approved HITL approval_token in pending_approvals."
                ),
                (
                    "Call execute_approved_retail_action with human_approved=False and "
                    "no fabricated token to generate a valid pending approval request "
                    "for a human operator to approve."
                ),
            )

    return None


def after_tool_callback(
    tool: Any,
    args: Dict[str, Any],
    tool_context: Any,
    tool_response: Dict[str, Any],
) -> Optional[Dict[str, Any]]:
    """Log ``tool_outcome`` with latency, end OTel span, and scrub raw payment card refs.

    Args:
        tool: ADK ``BaseTool`` (or callable) that finished executing.
        args: Tool keyword arguments dictionary.
        tool_context: ADK ``ToolContext``.
        tool_response: Raw dictionary returned by the tool.

    Returns:
        Scrubbed tool response dictionary with raw payment card numbers redacted.
    """
    tool_name = str(getattr(tool, "name", None) or getattr(tool, "__name__", str(tool)))
    agent_name, session_id = _extract_context_metadata(tool_context)
    call_key = (id(tool_context), tool_name)

    start_ts: Optional[float] = None
    span: Optional[Any] = None
    with _SPAN_LOCK:
        entry = _ACTIVE_TOOL_CALLS.pop(call_key, None)
        if entry is not None:
            start_ts, span = entry

    state = getattr(tool_context, "state", None)
    if start_ts is None and isinstance(state, dict):
        saved_ts = state.pop(f"_tool_start_{tool_name}", None)
        if isinstance(saved_ts, (int, float)):
            start_ts = float(saved_ts)
    elif isinstance(state, dict):
        state.pop(f"_tool_start_{tool_name}", None)

    latency_ms = (
        max(0.0, (time.perf_counter() - start_ts) * 1000.0) if start_ts is not None else 0.0
    )
    scrubbed_response = scrub_payment_cards(tool_response)
    status = (
        str(scrubbed_response.get("status", "ok"))
        if isinstance(scrubbed_response, dict)
        else "ok"
    )

    span_trace_id = get_current_trace_id()
    if span is not None:
        span_ctx = span.get_span_context()
        if span_ctx is not None and span_ctx.is_valid and span_ctx.trace_id != 0:
            span_trace_id = format(span_ctx.trace_id, "032x")
        span.set_attribute("tool.status", status)
        span.set_attribute("tool.latency_ms", round(latency_ms, 3))
        if status == "error":
            span.set_status(Status(StatusCode.ERROR, "Tool returned error status"))
        span.end()

    log_tool_outcome(
        tool_name,
        status,
        latency_ms,
        scrubbed_response,
        agent_name=agent_name,
        session_id=session_id,
        trace_id=span_trace_id,
    )

    # Record compact, PII-redacted tool history for downstream SelfEvalPolicyCritic checks.
    if isinstance(state, dict):
        history = list(state.get("tool_history") or [])
        safe_args = args if isinstance(args, dict) else {}
        history.append(
            redact_payload(
                {
                    "tool_name": tool_name,
                    "action_type": safe_args.get("action_type", ""),
                    "status": status,
                    "latency_ms": round(latency_ms, 3),
                }
            )
        )
        state["tool_history"] = history[-20:]

    return scrubbed_response


def after_model_callback(
    callback_context: Any,
    llm_response: Any,
) -> Optional[LlmResponse]:
    """Run ``SelfEvalPolicyCritic`` on final model output, redacting/annotating violations.

    Args:
        callback_context: ADK ``CallbackContext``.
        llm_response: ADK ``LlmResponse`` produced by the model.

    Returns:
        A sanitized ``LlmResponse`` when violations were detected and remediated, or
        ``None`` when the original response passed all policy checks.
    """
    raw_text = _extract_text_from_llm_response(llm_response)
    if not raw_text:
        return None

    log = get_logger("northstar_agent.guardrails")
    agent_name, session_id = _extract_context_metadata(callback_context)
    trace_id = get_current_trace_id()

    state = getattr(callback_context, "state", None)
    tool_history = state.get("tool_history") if isinstance(state, dict) else None

    critic = SelfEvalPolicyCritic()
    critique = critic.evaluate_response(raw_text, tool_history=tool_history)

    log.info(
        "self_eval_policy_critique",
        agent_name=agent_name,
        session_id=session_id,
        trace_id=trace_id,
        passed=critique.passed,
        compliance_score=critique.compliance_score,
        violation_count=len(critique.violations),
        violations=critique.violations,
    )

    if critique.passed:
        return None

    sanitized_text = critique.redacted_text
    if any(v.startswith("UNAPPROVED_HIGH_STAKES_CLAIM") for v in critique.violations):
        sanitized_text = (
            f"{sanitized_text}\n\n"
            "[Policy Guardrail Notice]: High-stakes refunds above "
            f"${REFUND_HITL_THRESHOLD_USD:.2f} and bulk restock POs "
            f"(>={RESTOCK_BULK_UNITS_THRESHOLD} units or >${RESTOCK_BULK_COST_THRESHOLD_USD:.2f}) "
            "require verified human-in-the-loop (HITL) approval before execution is finalized."
        )

    return _build_text_llm_response(sanitized_text)
