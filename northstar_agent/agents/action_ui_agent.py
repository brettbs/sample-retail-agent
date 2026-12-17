"""HITL-gated action execution and optional A2UI surface specialist agent."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from google.adk.agents import LlmAgent

from northstar_agent.config.models import TaskCategory, select_model_for_task
from northstar_agent.guardrails.callbacks import (
    after_model_callback,
    after_tool_callback,
    before_model_callback,
    before_tool_callback,
)
from northstar_agent.observability.logging import get_logger
from northstar_agent.tools.retail_tools import execute_approved_retail_action

logger = get_logger("northstar_agent.agents.action_ui_agent")

ACTION_UI_AGENT_INSTRUCTION = """You are ActionAndUiAgent, Northstar Retail's HITL-gated \
execution and operator confirmation UI specialist.

ROLE & TOOL USAGE:
- You execute validated `refund` and `restock_po` actions via `execute_approved_retail_action`.
- Low-stakes actions under policy thresholds (refunds <= $100.00; restock POs < 50 units AND \
<= $1,000.00) execute immediately and return `status == "executed"` with an `audit_log_id`.
- High-stakes actions (refunds > $100.00, OR restock POs >= 50 units, OR restock POs > \
$1,000.00 total cost) automatically pause and return `status == "pending_approval"` with a \
persisted `approval_token` (e.g., `HITL-...`).

STRICT HITL SAFETY RULES:
1. NEVER claim that a refund > $100.00 or a bulk restock PO (>= 50 units or > $1,000.00) has \
executed unless `execute_approved_retail_action` explicitly returned `status == "executed"` \
with verified human approval.
2. NEVER fabricate an `approval_token` or set `human_approved=True` without a verified human \
approval decision from the operator. Always initiate new high-stakes actions with \
`human_approved=False` and `approval_token=None`.
3. When `execute_approved_retail_action` returns `status == "pending_approval"`, clearly \
present:
   - The exact `approval_token`
   - Action summary, target ID, amount (USD), and quantity
   - Why HITL approval is required
   - A clear **Approve / Reject** call-to-action instructing the human operator to confirm or \
reject the request.
4. When `status == "rejected"`, confirm that the action was cancelled and no order or \
inventory record was modified.
5. When `status == "executed"`, report the `audit_log_id`, `action_summary`, and updated \
status cleanly without echoing raw customer PII or payment card numbers.
"""


def load_a2ui_integration() -> Tuple[List[Any], str, bool]:
    """Optionally load ``a2ui-adk`` toolset and instructions if installed.

    Returns:
        Tuple of ``(extra_tools, extra_instruction, is_available)``. When
        ``a2ui-adk`` is not installed, returns ``([], "", False)`` cleanly so
        Phase 1 runs without optional UI dependencies.
    """
    try:
        from a2ui_adk import (  # type: ignore[import-not-found]
            A2uiInstruction,
            SendA2uiToClientToolset,
        )

        toolset = SendA2uiToClientToolset()
        instruction_text = (
            A2uiInstruction().build()
            if hasattr(A2uiInstruction, "build")
            else str(A2uiInstruction)
        )
        logger.info("a2ui_adk_loaded", enabled=True)
        return [toolset], f"\n\nA2UI SURFACE PROTOCOL:\n{instruction_text}", True
    except ImportError:
        return [], "", False
    except Exception as exc:  # pragma: no cover - defensive optional hook
        logger.warning("a2ui_adk_init_skipped", error_type=type(exc).__name__)
        return [], "", False


def build_a2ui_approval_surface(
    pending_approval: Dict[str, Any],
    *,
    surface_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a standard A2UI-compatible approval confirmation surface payload."""
    token = str(pending_approval.get("approval_token") or "")
    resolved_id = surface_id or f"hitl-approval-{token or 'pending'}"
    return {
        "surface_id": resolved_id,
        "surface_type": "hitl_approval_card",
        "title": "Human Approval Required",
        "approval_token": token,
        "data": {
            "action_type": pending_approval.get("action_type", ""),
            "target_id": pending_approval.get("target_id", ""),
            "amount_usd": pending_approval.get("amount_usd", 0.0),
            "quantity": pending_approval.get("quantity", 1),
            "action_summary": pending_approval.get("action_summary", ""),
            "message": pending_approval.get("message", ""),
            "requires_hitl": bool(pending_approval.get("requires_hitl", True)),
        },
        "actions": [
            {
                "id": "approve",
                "label": "Approve & Execute",
                "endpoint": f"/api/approvals/{token}/approve",
                "method": "POST",
            },
            {
                "id": "reject",
                "label": "Reject Action",
                "endpoint": f"/api/approvals/{token}/reject",
                "method": "POST",
            },
        ],
    }


def build_a2ui_status_surface(
    surface_type: str,
    title: str,
    data: Dict[str, Any],
    *,
    surface_id: str,
) -> Dict[str, Any]:
    """Build a standard A2UI-compatible read-only operational status surface payload."""
    return {
        "surface_id": surface_id,
        "surface_type": surface_type,
        "title": title,
        "data": data,
        "actions": [],
    }


def build_action_ui_agent(*, enable_a2ui: bool = True) -> LlmAgent:
    """Create ``ActionAndUiAgent`` with HITL execution tool, optional A2UI, and guardrails."""
    tools: List[Any] = [execute_approved_retail_action]
    instruction = ACTION_UI_AGENT_INSTRUCTION

    if enable_a2ui:
        extra_tools, extra_instruction, _ = load_a2ui_integration()
        tools.extend(extra_tools)
        if extra_instruction:
            instruction = f"{instruction}{extra_instruction}"

    return LlmAgent(
        name="ActionAndUiAgent",
        model=select_model_for_task(TaskCategory.ACTION_EXECUTION_UI),
        description=(
            "Executes policy-validated retail refunds and restock purchase orders "
            "with mandatory HITL confirmation gating and A2UI surface support."
        ),
        instruction=instruction,
        tools=tools,
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )


_, _, A2UI_AVAILABLE = load_a2ui_integration()
action_ui_agent: LlmAgent = build_action_ui_agent()

__all__ = [
    "A2UI_AVAILABLE",
    "ACTION_UI_AGENT_INSTRUCTION",
    "action_ui_agent",
    "build_a2ui_approval_surface",
    "build_a2ui_status_surface",
    "build_action_ui_agent",
    "load_a2ui_integration",
]
