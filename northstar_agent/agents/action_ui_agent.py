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


def _build_a2ui_envelope(
    surface_id: str,
    components: List[Dict[str, Any]],
    data: Dict[str, Any],
    *,
    root_id: str = "root",
) -> Dict[str, Any]:
    """Assemble a declarative A2UI surface payload (beginRendering + components + dataModel)."""
    return {
        "version": "0.8",
        "surfaceId": surface_id,
        "beginRendering": {
            "surfaceId": surface_id,
            "root": root_id,
        },
        "surfaceUpdate": {
            "surfaceId": surface_id,
            "components": components,
        },
        "dataModelUpdate": {
            "surfaceId": surface_id,
            "data": data,
        },
    }


def build_a2ui_approval_surface(
    pending_approval: Dict[str, Any],
    *,
    surface_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a standard A2UI-compatible approval confirmation surface payload."""
    token = str(pending_approval.get("approval_token") or "")
    resolved_id = surface_id or f"hitl-approval-{token or 'pending'}"
    amount_val = float(pending_approval.get("amount_usd") or 0.0)
    action_type = str(pending_approval.get("action_type") or "")
    target_id = str(pending_approval.get("target_id") or "")
    quantity = int(pending_approval.get("quantity") or 1)
    action_summary = str(pending_approval.get("action_summary") or "")
    message = str(pending_approval.get("message") or "")
    requires_hitl = bool(pending_approval.get("requires_hitl", True))

    data: Dict[str, Any] = {
        "action_type": action_type,
        "target_id": target_id,
        "amount_usd": amount_val,
        "quantity": quantity,
        "action_summary": action_summary,
        "message": message,
        "requires_hitl": requires_hitl,
    }
    actions: List[Dict[str, Any]] = [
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
    ]

    a2ui_data: Dict[str, Any] = {
        **data,
        "approval_token": token,
        "amount_formatted": f"${amount_val:,.2f}",
        "action_label": action_type.replace("_", " ").upper() or "ACTION",
        "reviewer_note": "",
    }
    components: List[Dict[str, Any]] = [
        {
            "id": "root",
            "component": {
                "Card": {
                    "tone": "warning",
                    "children": [
                        "header",
                        "summary_msg",
                        "details",
                        "divider",
                        "reviewer_note_field",
                        "actions_row",
                    ],
                }
            },
        },
        {
            "id": "header",
            "component": {
                "Row": {
                    "justify": "between",
                    "children": ["title", "token_badge"],
                }
            },
        },
        {
            "id": "title",
            "component": {
                "Text": {
                    "usageHint": "h3",
                    "text": {"literalString": "Human Approval Required"},
                }
            },
        },
        {
            "id": "token_badge",
            "component": {
                "Badge": {
                    "tone": "warning",
                    "label": {"path": "/approval_token"},
                }
            },
        },
        {
            "id": "summary_msg",
            "component": {
                "Text": {
                    "usageHint": "body",
                    "text": {"path": "/message"},
                }
            },
        },
        {
            "id": "details",
            "component": {
                "KeyValueList": {
                    "items": [
                        {"label": "Action Type", "value": {"path": "/action_label"}},
                        {"label": "Target ID", "value": {"path": "/target_id"}},
                        {"label": "Amount", "value": {"path": "/amount_formatted"}},
                        {"label": "Quantity", "value": {"path": "/quantity"}},
                        {"label": "Summary", "value": {"path": "/action_summary"}},
                    ]
                }
            },
        },
        {"id": "divider", "component": {"Divider": {}}},
        {
            "id": "reviewer_note_field",
            "component": {
                "TextField": {
                    "label": "Reviewer Note (optional)",
                    "placeholder": "Add approval or rejection rationale...",
                    "valuePath": "/reviewer_note",
                }
            },
        },
        {
            "id": "actions_row",
            "component": {
                "Row": {
                    "gap": "sm",
                    "children": ["approve_btn", "reject_btn"],
                }
            },
        },
        {
            "id": "approve_btn",
            "component": {
                "Button": {
                    "label": "Approve & Execute",
                    "variant": "primary",
                    "action": {
                        "type": "http",
                        "method": "POST",
                        "endpoint": f"/api/approvals/{token}/approve",
                        "bodyPaths": {"reviewer_note": "/reviewer_note"},
                        "includeSession": True,
                    },
                }
            },
        },
        {
            "id": "reject_btn",
            "component": {
                "Button": {
                    "label": "Reject Action",
                    "variant": "danger",
                    "action": {
                        "type": "http",
                        "method": "POST",
                        "endpoint": f"/api/approvals/{token}/reject",
                        "bodyPaths": {"reviewer_note": "/reviewer_note"},
                        "includeSession": True,
                    },
                }
            },
        },
    ]

    return {
        "surface_id": resolved_id,
        "surface_type": "hitl_approval_card",
        "title": "Human Approval Required",
        "approval_token": token,
        "data": data,
        "actions": actions,
        "a2ui": _build_a2ui_envelope(resolved_id, components, a2ui_data),
    }


def _build_status_a2ui_components(
    surface_type: str,
    title: str,
    data: Dict[str, Any],
) -> Tuple[List[Dict[str, Any]], Dict[str, Any], List[Dict[str, Any]]]:
    """Build declarative A2UI components, dataModel, and quick actions for status surfaces."""
    quick_actions: List[Dict[str, Any]] = []

    if surface_type == "order_status_card":
        orders = list(data.get("orders") or [])
        formatted_orders: List[Dict[str, Any]] = []
        for order in orders:
            formatted_orders.append(
                {
                    **order,
                    "total_formatted": f"${float(order.get('total_amount') or 0.0):,.2f}",
                }
            )
        first = orders[0] if orders else {}
        status_label = str(first.get("status") or "found").upper()
        badge_tone = "success" if status_label == "DELIVERED" else "info"

        root_children = ["header", "orders_table"]
        components: List[Dict[str, Any]] = [
            {
                "id": "header",
                "component": {
                    "Row": {
                        "justify": "between",
                        "children": ["title", "status_badge"],
                    }
                },
            },
            {
                "id": "title",
                "component": {
                    "Text": {"usageHint": "h3", "text": {"literalString": title}}
                },
            },
            {
                "id": "status_badge",
                "component": {
                    "Badge": {
                        "tone": badge_tone,
                        "label": {"literalString": status_label},
                    }
                },
            },
            {
                "id": "orders_table",
                "component": {
                    "DataTable": {
                        "rowsPath": "/orders",
                        "columns": [
                            {"key": "order_id", "label": "Order"},
                            {"key": "customer_name", "label": "Customer"},
                            {"key": "sku_id", "label": "SKU"},
                            {"key": "sku_name", "label": "Product"},
                            {"key": "quantity", "label": "Qty", "align": "right"},
                            {"key": "total_formatted", "label": "Total", "align": "right"},
                            {"key": "status", "label": "Status"},
                            {"key": "order_date", "label": "Date"},
                        ],
                    }
                },
            },
        ]

        action_btn_ids: List[str] = []
        if first.get("order_id") and str(first.get("status", "")).lower() == "delivered":
            oid = first["order_id"]
            refund_prompt = f"Refund order {oid} due to product defect"
            quick_actions.append(
                {"id": f"refund-{oid}", "label": f"Request Refund ({oid})", "prompt": refund_prompt}
            )
            action_btn_ids.append("quick_refund_btn")
            components.append(
                {
                    "id": "quick_refund_btn",
                    "component": {
                        "Button": {
                            "label": f"Request Refund ({oid})",
                            "variant": "secondary",
                            "action": {"type": "chat_prompt", "prompt": refund_prompt},
                        }
                    },
                }
            )
        if first.get("sku_id"):
            sku_id = first["sku_id"]
            inv_prompt = f"Check inventory for {sku_id}"
            quick_actions.append(
                {"id": f"inv-{sku_id}", "label": f"Check {sku_id} Stock", "prompt": inv_prompt}
            )
            action_btn_ids.append("quick_inv_btn")
            components.append(
                {
                    "id": "quick_inv_btn",
                    "component": {
                        "Button": {
                            "label": f"Check {sku_id} Stock",
                            "variant": "secondary",
                            "action": {"type": "chat_prompt", "prompt": inv_prompt},
                        }
                    },
                }
            )
        if action_btn_ids:
            root_children.extend(["divider", "actions_row"])
            components.append({"id": "divider", "component": {"Divider": {}}})
            components.append(
                {
                    "id": "actions_row",
                    "component": {"Row": {"gap": "sm", "children": action_btn_ids}},
                }
            )

        components.insert(
            0,
            {"id": "root", "component": {"Card": {"tone": "info", "children": root_children}}},
        )
        return components, {**data, "orders": formatted_orders}, quick_actions

    if surface_type == "inventory_status_card":
        items = list(data.get("items") or [])
        formatted_items: List[Dict[str, Any]] = []
        for item in items:
            margin_pct = float(item.get("gross_margin_pct") or 0.0)
            formatted_items.append(
                {
                    **item,
                    "margin_formatted": f"{margin_pct:.1f}%",
                    "stock_ratio": f"{item.get('on_hand', 0)} / {item.get('reorder_point', 0)}",
                }
            )
        low_count = int(data.get("low_stock_count") or 0)
        crit_count = int(data.get("critical_stock_count") or 0)
        card_tone = "warning" if crit_count > 0 else "info"
        badge_label = f"{low_count} low / {crit_count} critical"

        root_children = ["header", "inventory_table"]
        components = [
            {
                "id": "header",
                "component": {
                    "Row": {
                        "justify": "between",
                        "children": ["title", "stock_badge"],
                    }
                },
            },
            {
                "id": "title",
                "component": {
                    "Text": {"usageHint": "h3", "text": {"literalString": title}}
                },
            },
            {
                "id": "stock_badge",
                "component": {
                    "Badge": {
                        "tone": "danger" if crit_count > 0 else "info",
                        "label": {"literalString": badge_label},
                    }
                },
            },
            {
                "id": "inventory_table",
                "component": {
                    "DataTable": {
                        "rowsPath": "/items",
                        "columns": [
                            {"key": "sku_id", "label": "SKU"},
                            {"key": "name", "label": "Product"},
                            {"key": "store_id", "label": "Store"},
                            {"key": "stock_ratio", "label": "On Hand / Reorder", "align": "right"},
                            {"key": "stock_status", "label": "Status"},
                            {"key": "margin_formatted", "label": "Margin", "align": "right"},
                            {
                                "key": "recommended_reorder_qty",
                                "label": "Rec. PO",
                                "align": "right",
                            },
                        ],
                    }
                },
            },
        ]

        action_btn_ids = []
        for idx, item in enumerate(items[:2]):
            if item.get("stock_status") in {"critical", "low"} and item.get("sku_id"):
                sku = item["sku_id"]
                qty = max(1, int(item.get("recommended_reorder_qty") or 20))
                po_prompt = f"Create a restock PO for {qty} units of {sku}"
                btn_id = f"quick_po_btn_{idx}"
                quick_actions.append(
                    {
                        "id": f"restock-{sku}",
                        "label": f"Restock {sku} ({qty}u)",
                        "prompt": po_prompt,
                    }
                )
                action_btn_ids.append(btn_id)
                components.append(
                    {
                        "id": btn_id,
                        "component": {
                            "Button": {
                                "label": f"Restock {sku} ({qty}u)",
                                "variant": "secondary",
                                "action": {"type": "chat_prompt", "prompt": po_prompt},
                            }
                        },
                    }
                )
        if action_btn_ids:
            root_children.extend(["divider", "actions_row"])
            components.append({"id": "divider", "component": {"Divider": {}}})
            components.append(
                {
                    "id": "actions_row",
                    "component": {"Row": {"gap": "sm", "children": action_btn_ids}},
                }
            )

        components.insert(
            0,
            {"id": "root", "component": {"Card": {"tone": card_tone, "children": root_children}}},
        )
        return components, {**data, "items": formatted_items}, quick_actions

    if surface_type == "action_executed_card":
        amount_val = float(data.get("amount_usd") or 0.0)
        a2ui_data = {**data, "amount_formatted": f"${amount_val:,.2f}"}
        components = [
            {
                "id": "root",
                "component": {
                    "Card": {
                        "tone": "success",
                        "children": ["header", "details"],
                    }
                },
            },
            {
                "id": "header",
                "component": {
                    "Row": {
                        "justify": "between",
                        "children": ["title", "done_badge"],
                    }
                },
            },
            {
                "id": "title",
                "component": {
                    "Text": {"usageHint": "h3", "text": {"literalString": title}}
                },
            },
            {
                "id": "done_badge",
                "component": {
                    "Badge": {"tone": "success", "label": {"literalString": "EXECUTED"}}
                },
            },
            {
                "id": "details",
                "component": {
                    "KeyValueList": {
                        "items": [
                            {"label": "Action", "value": {"path": "/action_type"}},
                            {"label": "Target", "value": {"path": "/target_id"}},
                            {"label": "Amount", "value": {"path": "/amount_formatted"}},
                            {"label": "Quantity", "value": {"path": "/quantity"}},
                            {"label": "Audit Log ID", "value": {"path": "/audit_log_id"}},
                            {"label": "Summary", "value": {"path": "/action_summary"}},
                        ]
                    }
                },
            },
        ]
        return components, a2ui_data, quick_actions

    if surface_type == "policy_warning_card":
        warnings_list = list(data.get("policy_warnings") or [])
        amount_val = float(data.get("amount_usd") or 0.0)
        a2ui_data = {
            **data,
            "amount_formatted": f"${amount_val:,.2f}",
            "warnings_text": "; ".join(str(w) for w in warnings_list) or "Policy check failed.",
        }
        components = [
            {
                "id": "root",
                "component": {
                    "Card": {
                        "tone": "danger",
                        "children": ["header", "details", "warning_body"],
                    }
                },
            },
            {
                "id": "header",
                "component": {
                    "Row": {
                        "justify": "between",
                        "children": ["title", "warn_badge"],
                    }
                },
            },
            {
                "id": "title",
                "component": {
                    "Text": {"usageHint": "h3", "text": {"literalString": title}}
                },
            },
            {
                "id": "warn_badge",
                "component": {
                    "Badge": {"tone": "danger", "label": {"literalString": "POLICY BLOCKED"}}
                },
            },
            {
                "id": "details",
                "component": {
                    "KeyValueList": {
                        "items": [
                            {"label": "Order ID", "value": {"path": "/order_id"}},
                            {"label": "Amount", "value": {"path": "/amount_formatted"}},
                        ]
                    }
                },
            },
            {
                "id": "warning_body",
                "component": {
                    "Text": {"usageHint": "body", "text": {"path": "/warnings_text"}}
                },
            },
        ]
        return components, a2ui_data, quick_actions

    kv_items = [
        {"label": key.replace("_", " ").title(), "value": {"path": f"/{key}"}}
        for key, value in data.items()
        if not isinstance(value, (dict, list))
    ]
    components = [
        {
            "id": "root",
            "component": {
                "Card": {"tone": "neutral", "children": ["title", "details"]}
            },
        },
        {
            "id": "title",
            "component": {
                "Text": {"usageHint": "h3", "text": {"literalString": title}}
            },
        },
        {"id": "details", "component": {"KeyValueList": {"items": kv_items}}},
    ]
    return components, dict(data), quick_actions


def build_a2ui_status_surface(
    surface_type: str,
    title: str,
    data: Dict[str, Any],
    *,
    surface_id: str,
) -> Dict[str, Any]:
    """Build a standard A2UI-compatible read-only operational status surface payload."""
    components, a2ui_data, quick_actions = _build_status_a2ui_components(
        surface_type, title, data
    )
    return {
        "surface_id": surface_id,
        "surface_type": surface_type,
        "title": title,
        "data": data,
        "actions": quick_actions,
        "a2ui": _build_a2ui_envelope(surface_id, components, a2ui_data),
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
