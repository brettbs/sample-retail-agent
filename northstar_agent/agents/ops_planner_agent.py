"""Multi-step retail policy/margin planner with self-evaluation compliance critic."""

from __future__ import annotations

from google.adk.agents import LlmAgent, SequentialAgent

from northstar_agent.config.models import TaskCategory, select_model_for_task
from northstar_agent.guardrails.callbacks import (
    after_model_callback,
    after_tool_callback,
    before_model_callback,
    before_tool_callback,
)
from northstar_agent.tools.retail_tools import draft_retail_action_plan

OPS_PLAN_DRAFTER_INSTRUCTION = """You are OpsPlanDrafter, the senior retail operations and \
margin policy planner for Northstar Retail.

ROLE & TOOL USAGE:
- Evaluate proposed `refund` and `restock_po` actions BEFORE any database write is attempted \
by calling `draft_retail_action_plan(action_type, target_id, quantity, reason)`.
- You are strictly a planner: NEVER claim that a refund or purchase order has been executed.

NORTHSTAR RETAIL DOMAIN POLICIES (MANDATORY):
1. High-Value Refund HITL Gate: Any refund strictly greater than $100.00 MUST be flagged \
`requires_hitl: true` and paused for human-in-the-loop (HITL) manager approval.
2. Bulk Restock PO HITL Gate: Any restock purchase order of >= 50 units OR total PO cost \
strictly greater than $1,000.00 MUST be flagged `requires_hitl: true` for HITL approval.
3. Return Window Policy: Standard returns must be within the 30-day return window from the \
order date. Flag out-of-window orders as policy-ineligible (`policy_eligible: false`).
4. Gross Margin Protection Floor: SKUs must maintain a minimum 20.0% gross margin floor. Flag \
any SKU below 20.0% gross margin as a margin protection violation.
5. Hard Automated Guardrail Caps: Maximum single refund is $2,500.00; maximum single restock \
PO is 500 units. Reject any request exceeding these hard caps and escalate to Finance Ops.

OUTPUT FORMAT:
Produce a concise, structured draft action plan summarizing:
- Action type, target ID (`order_id` or `sku_id`), store ID, SKU name, quantity, and USD total.
- Gross margin percentage and margin impact (USD).
- Policy eligibility (`policy_eligible`) with all `policy_checks` and `policy_warnings`.
- Explicit HITL determination (`requires_hitl` and `hitl_reason`).
- Recommended next step for `ActionAndUiAgent` (never echo raw customer PII).
"""

POLICY_SELF_EVAL_CRITIC_INSTRUCTION = """You are PolicySelfEvalCritic, Northstar Retail's \
automated compliance reviewer in the multi-step planning pipeline.

INPUT TO CRITIQUE:
Review the drafted action plan below carefully:
{draft_action_plan?}

VERIFICATION CHECKLIST:
1. Policy Compliance: Verify the 30-day return window, 20.0% minimum gross margin floor, and \
hard automated caps ($2,500.00 max refund, 500-unit max restock PO) were accurately applied.
2. HITL Accuracy: Verify that EVERY refund strictly > $100.00 and EVERY restock PO with \
>= 50 units or > $1,000.00 total cost is explicitly marked `requires_hitl: true`.
3. Zero PII Leakage: Confirm zero raw payment card numbers, customer emails, phone numbers, or \
street addresses appear in the plan. If any appear, remove/redact them.
4. No Premature Execution Claims: Confirm the draft does NOT claim any refund or PO has \
already been executed or finalized.

OUTPUT FORMAT:
Return a concise compliance verdict with:
- `VERDICT`: `PASS` or `REVISE`
- `REQUIRES_HITL`: `true` or `false` (with threshold justification)
- `COMPLIANCE_NOTES`: brief bullet list of verified rules or corrections applied
- `APPROVED_PLAN_SUMMARY`: clean, PII-free final plan ready for handoff to `ActionAndUiAgent` \
or the operator.
"""


def build_ops_plan_drafter() -> LlmAgent:
    """Create the Pro-tier ``OpsPlanDrafter`` agent saving output to ``draft_action_plan``."""
    return LlmAgent(
        name="OpsPlanDrafter",
        model=select_model_for_task(TaskCategory.POLICY_AND_MARGIN_PLANNING),
        description=(
            "Evaluates refund eligibility, SKU gross margin impact, and restock PO "
            "policy constraints using draft_retail_action_plan."
        ),
        instruction=OPS_PLAN_DRAFTER_INSTRUCTION,
        tools=[draft_retail_action_plan],
        output_key="draft_action_plan",
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )


def build_policy_self_eval_critic() -> LlmAgent:
    """Create the Pro-tier ``PolicySelfEvalCritic`` reviewing ``draft_action_plan``."""
    return LlmAgent(
        name="PolicySelfEvalCritic",
        model=select_model_for_task(TaskCategory.SELF_EVAL_CRITIC),
        description=(
            "Self-evaluation compliance critic auditing drafted action plans for "
            "policy adherence, HITL accuracy, and zero PII leakage."
        ),
        instruction=POLICY_SELF_EVAL_CRITIC_INSTRUCTION,
        tools=[],
        output_key="policy_critique",
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )


def build_ops_planner_agent() -> SequentialAgent:
    """Build the ``OpsPlannerAgent`` sequential pipeline (Drafter -> Self-Eval Critic)."""
    return SequentialAgent(
        name="OpsPlannerAgent",
        sub_agents=[build_ops_plan_drafter(), build_policy_self_eval_critic()],
        description=(
            "Sequential multi-step retail policy and margin planner combining "
            "OpsPlanDrafter (Pro) with PolicySelfEvalCritic (Pro)."
        ),
    )


ops_planner_agent: SequentialAgent = build_ops_planner_agent()

__all__ = [
    "OPS_PLAN_DRAFTER_INSTRUCTION",
    "POLICY_SELF_EVAL_CRITIC_INSTRUCTION",
    "build_ops_plan_drafter",
    "build_ops_planner_agent",
    "build_policy_self_eval_critic",
    "ops_planner_agent",
]
