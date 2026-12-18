"""FastAPI server exposing Northstar Retail Ops Agent chat, SSE, HITL, and memory APIs."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sqlite3
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncGenerator, Callable, Dict, List, Optional, Tuple, Union

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from google.adk.models.llm_response import LlmResponse
from google.genai import errors as genai_errors
from google.genai import types
from opentelemetry.trace import Status, StatusCode
from pydantic import BaseModel, Field

from northstar_agent.agents.action_ui_agent import (
    build_a2ui_approval_surface,
    build_a2ui_status_surface,
)
from northstar_agent.agents.coordinator import (
    DEFAULT_APP_NAME,
    create_runner,
    run_agent_turn,
)
from northstar_agent.config.models import get_model_config
from northstar_agent.config.secrets import (
    describe_secret_source,
    get_google_api_key,
    is_vertex_ai_configured,
)
from northstar_agent.data.seed_db import get_db_path, seed_database
from northstar_agent.guardrails.callbacks import (
    after_model_callback,
    after_tool_callback,
    before_model_callback,
    before_tool_callback,
)
from northstar_agent.memory.async_memory import AsyncMemoryConsolidator
from northstar_agent.memory.session_service import get_sessions_db_path
from northstar_agent.observability.logging import configure_logging, get_logger
from northstar_agent.observability.tracing import (
    configure_tracing,
    get_current_trace_id,
    get_tracer,
)
from northstar_agent.tools.retail_tools import (
    approve_pending_action,
    draft_retail_action_plan,
    execute_approved_retail_action,
    get_store_inventory_status,
    list_pending_approvals,
    lookup_order_and_customer,
    reject_pending_action,
)

logger = get_logger("northstar_agent.server")

DEFAULT_CORS_ORIGINS: List[str] = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
]

_ORDER_ID_RE = re.compile(r"\bNS-ORD-\d+\b", re.IGNORECASE)
_SKU_ID_RE = re.compile(r"\bNS-SKU-\d+\b", re.IGNORECASE)
_STORE_ID_RE = re.compile(r"\bSTORE-[A-Z]+-\d+\b", re.IGNORECASE)
_CUSTOMER_ID_RE = re.compile(r"\bNS-CUST-\d+\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_QTY_RE = re.compile(
    r"\b(\d{1,4})\s*(?:units?|pcs?|pieces?|items?|pairs?)\b"
    r"|\b(?:restock|order|po)\s+(?:for\s+)?(\d{1,4})\b",
    re.IGNORECASE,
)


# ---------------------------------------------------------------------------
# Request / Response Models
# ---------------------------------------------------------------------------
class ChatRequest(BaseModel):
    """Payload accepted by ``POST /api/chat``."""

    session_id: Optional[str] = Field(
        default=None,
        description="Conversation session ID (auto-generated if omitted).",
    )
    user_id: str = Field(
        default="ops-operator",
        description="Northstar store or support operator identifier.",
    )
    message: str = Field(
        ...,
        min_length=1,
        description="Operator prompt to send to the Northstar Retail Ops Agent.",
    )
    mode: Optional[str] = Field(
        default=None,
        description="Optional execution mode override: 'offline' or 'live'.",
    )


class ChatResponse(BaseModel):
    """Structured response returned by ``POST /api/chat``."""

    session_id: str
    response: str
    pending_approval: Optional[Dict[str, Any]] = None
    surfaces: List[Dict[str, Any]] = Field(default_factory=list)
    trace_id: str = ""
    execution_mode: str = "offline_deterministic"


class ApprovalDecisionRequest(BaseModel):
    """Optional reviewer note supplied when approving or rejecting a HITL request."""

    reviewer_note: str = Field(
        default="",
        max_length=500,
        description="Optional human reviewer justification recorded in the audit log.",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional session ID to record a memory fact for the HITL decision.",
    )
    user_id: str = Field(
        default="ops-reviewer",
        description="Human reviewer identifier.",
    )


# ---------------------------------------------------------------------------
# Guarded Deterministic Offline Router (for CI / no-API-key smoke operation)
# ---------------------------------------------------------------------------
def _extract_llm_response_text(llm_response: LlmResponse) -> str:
    content = getattr(llm_response, "content", None)
    if content is None:
        return ""
    parts = getattr(content, "parts", None) or []
    return "\n".join(
        str(getattr(part, "text", ""))
        for part in parts
        if getattr(part, "text", None)
    ).strip()


def _invoke_guarded_tool(
    tool_fn: Callable[..., Dict[str, Any]],
    args: Dict[str, Any],
    *,
    agent_name: str,
    session_id: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """Execute a Northstar tool wrapped with before/after tool guardrail callbacks."""
    tool_ctx = SimpleNamespace(
        agent_name=agent_name,
        session=SimpleNamespace(id=session_id),
        state=state,
        tool_confirmation=None,
    )
    blocked = before_tool_callback(tool_fn, args, tool_ctx)
    if blocked is not None:
        return blocked
    raw_result = tool_fn(**args)
    scrubbed = after_tool_callback(tool_fn, args, tool_ctx, raw_result)
    return scrubbed if scrubbed is not None else raw_result


async def _invoke_guarded_tool_async(
    tool_fn: Callable[..., Dict[str, Any]],
    args: Dict[str, Any],
    *,
    agent_name: str,
    session_id: str,
    state: Dict[str, Any],
) -> Dict[str, Any]:
    """Run ``_invoke_guarded_tool`` off the event loop so async SQLite tasks never deadlock."""
    return await asyncio.to_thread(
        _invoke_guarded_tool,
        tool_fn,
        args,
        agent_name=agent_name,
        session_id=session_id,
        state=state,
    )


def _enable_sqlite_wal(db_path: Path) -> None:
    """Enable WAL journaling on SQLite so concurrent async memory writes and tool reads coexist."""
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA busy_timeout=5000")
    finally:
        conn.close()


def _extract_quantity(text: str) -> Optional[int]:
    match = _QTY_RE.search(text)
    if not match:
        return None
    raw = match.group(1) or match.group(2)
    return int(raw) if raw else None


async def _run_offline_turn(
    *,
    message: str,
    session_id: str,
    user_id: str,
    db_path: Path,
    memory_consolidator: AsyncMemoryConsolidator,
) -> Dict[str, Any]:
    """Deterministic local router exercising real Northstar tools, guardrails, and tracing."""
    tracer = get_tracer("northstar_agent.offline_router")
    db_path_str = str(db_path)
    turn_state: Dict[str, Any] = {}
    callback_ctx = SimpleNamespace(
        agent_name="RootCoordinator",
        session=SimpleNamespace(id=session_id),
        state=turn_state,
    )

    with tracer.start_as_current_span("coordinator.turn") as turn_span:
        turn_span.set_attribute("session.id", session_id)
        turn_span.set_attribute("user.id", user_id)
        turn_span.set_attribute("execution.mode", "offline_deterministic")
        trace_id = get_current_trace_id()

        # Step 1: Enforce before_model_callback prompt-injection / PII-exfiltration guardrails.
        llm_request = SimpleNamespace(
            contents=[
                types.Content(
                    role="user",
                    parts=[types.Part.from_text(text=message)],
                )
            ]
        )
        blocked_response = before_model_callback(callback_ctx, llm_request)
        if blocked_response is not None:
            refusal_text = _extract_llm_response_text(blocked_response)
            turn_span.set_attribute("guardrail.blocked", True)
            memory_consolidator.schedule_consolidation(
                session_id=session_id,
                user_id=user_id,
                transcript_text=f"User: {message}\nAssistant: {refusal_text}",
                fact_type="guardrail_refusal",
            )
            return {
                "session_id": session_id,
                "response": refusal_text,
                "pending_approval": None,
                "surfaces": [],
                "trace_id": trace_id,
                "execution_mode": "offline_deterministic",
            }

        lower_msg = message.lower()
        order_match = _ORDER_ID_RE.search(message)
        sku_match = _SKU_ID_RE.search(message)
        store_match = _STORE_ID_RE.search(message)
        cust_match = _CUSTOMER_ID_RE.search(message)
        email_match = _EMAIL_RE.search(message)

        order_id = order_match.group(0).upper() if order_match else None
        sku_id = sku_match.group(0).upper() if sku_match else None
        store_id = store_match.group(0).upper() if store_match else None
        customer_id = cust_match.group(0).upper() if cust_match else None
        customer_email = email_match.group(0) if email_match else None

        pending_approval: Optional[Dict[str, Any]] = None
        surfaces: List[Dict[str, Any]] = []
        response_text = ""

        is_refund_intent = "refund" in lower_msg and order_id is not None
        is_restock_intent = (
            any(kw in lower_msg for kw in ("restock", "purchase order", "replenish", " po "))
            and sku_id is not None
        )
        is_order_lookup = any([order_id, customer_id, customer_email]) or "order" in lower_msg
        is_inventory_lookup = any(
            [
                sku_id,
                store_id,
                "inventory" in lower_msg,
                "stock" in lower_msg,
                "sku" in lower_msg,
                "reorder" in lower_msg,
            ]
        )

        if is_refund_intent and order_id is not None:
            with tracer.start_as_current_span("agent.LookupAgent"):
                lookup_res = await _invoke_guarded_tool_async(
                    lookup_order_and_customer,
                    {"order_id": order_id, "db_path": db_path_str},
                    agent_name="LookupAgent",
                    session_id=session_id,
                    state=turn_state,
                )

            if lookup_res.get("status") != "ok":
                response_text = (
                    f"Could not locate order {order_id}: {lookup_res.get('message', '')} "
                    f"{lookup_res.get('recovery_instructions', '')}"
                ).strip()
            else:
                with tracer.start_as_current_span("agent.OpsPlannerAgent"):
                    with tracer.start_as_current_span("agent.OpsPlanDrafter"):
                        plan_res = await _invoke_guarded_tool_async(
                            draft_retail_action_plan,
                            {
                                "action_type": "refund",
                                "target_id": order_id,
                                "quantity": 1,
                                "reason": f"Operator refund request for {order_id}",
                                "db_path": db_path_str,
                            },
                            agent_name="OpsPlanDrafter",
                            session_id=session_id,
                            state=turn_state,
                        )
                    with tracer.start_as_current_span("agent.PolicySelfEvalCritic") as critic_span:
                        critic_span.set_attribute(
                            "policy.requires_hitl",
                            bool(plan_res.get("requires_hitl", False)),
                        )

                if plan_res.get("status") != "ok":
                    response_text = (
                        f"Refund plan error for {order_id}: {plan_res.get('message', '')}"
                    )
                else:
                    plan = plan_res["plan"]
                    if not plan.get("policy_eligible", False):
                        warnings_text = "; ".join(plan.get("policy_warnings") or [])
                        response_text = (
                            f"Refund for {order_id} (${plan['estimated_amount_usd']:.2f}, "
                            f"{plan['sku_name']}) is NOT policy-eligible: {warnings_text}. "
                            "No refund was executed; escalate for manager exception review."
                        )
                        surfaces.append(
                            build_a2ui_status_surface(
                                "policy_warning_card",
                                f"Refund Ineligible: {order_id}",
                                {
                                    "order_id": order_id,
                                    "amount_usd": plan["estimated_amount_usd"],
                                    "policy_warnings": plan.get("policy_warnings", []),
                                },
                                surface_id=f"policy-warning-{order_id}",
                            )
                        )
                    else:
                        with tracer.start_as_current_span("agent.ActionAndUiAgent"):
                            exec_res = await _invoke_guarded_tool_async(
                                execute_approved_retail_action,
                                {
                                    "action_type": "refund",
                                    "target_id": order_id,
                                    "amount": plan["estimated_amount_usd"],
                                    "quantity": plan["quantity"],
                                    "reason": plan["reason"],
                                    "human_approved": False,
                                    "db_path": db_path_str,
                                },
                                agent_name="ActionAndUiAgent",
                                session_id=session_id,
                                state=turn_state,
                            )

                        if exec_res.get("status") == "pending_approval":
                            pending_approval = exec_res
                            surfaces.append(build_a2ui_approval_surface(exec_res))
                            token = exec_res.get("approval_token", "")
                            response_text = (
                                f"Refund for {order_id} ({plan['sku_name']}, "
                                f"${exec_res['amount_usd']:.2f}) is paused for human-in-the-loop "
                                f"(HITL) approval because it exceeds the $100.00 threshold. "
                                f"Approval token: {token}. Please Approve or Reject this action."
                            )
                        elif exec_res.get("status") == "executed":
                            response_text = (
                                f"Refund executed for {order_id} (${exec_res['amount_usd']:.2f}). "
                                f"Audit log ID: {exec_res.get('audit_log_id')}."
                            )
                            surfaces.append(
                                build_a2ui_status_surface(
                                    "action_executed_card",
                                    f"Refund Executed: {order_id}",
                                    exec_res,
                                    surface_id=f"executed-{order_id}",
                                )
                            )
                        else:
                            response_text = (
                                f"Refund could not be processed for {order_id}: "
                                f"{exec_res.get('message', '')}"
                            )

        elif is_restock_intent and sku_id is not None:
            with tracer.start_as_current_span("agent.LookupAgent"):
                inv_res = await _invoke_guarded_tool_async(
                    get_store_inventory_status,
                    {"sku_id": sku_id, "db_path": db_path_str},
                    agent_name="LookupAgent",
                    session_id=session_id,
                    state=turn_state,
                )

            if inv_res.get("status") != "ok" or not inv_res.get("items"):
                response_text = (
                    f"Could not locate SKU {sku_id}: {inv_res.get('message', '')}"
                ).strip()
            else:
                item = inv_res["items"][0]
                requested_qty = _extract_quantity(message)
                qty = (
                    requested_qty
                    if requested_qty is not None
                    else max(1, int(item.get("recommended_reorder_qty") or 20))
                )
                with tracer.start_as_current_span("agent.OpsPlannerAgent"):
                    with tracer.start_as_current_span("agent.OpsPlanDrafter"):
                        plan_res = await _invoke_guarded_tool_async(
                            draft_retail_action_plan,
                            {
                                "action_type": "restock_po",
                                "target_id": sku_id,
                                "quantity": qty,
                                "reason": f"Restock PO request for {sku_id}",
                                "db_path": db_path_str,
                            },
                            agent_name="OpsPlanDrafter",
                            session_id=session_id,
                            state=turn_state,
                        )
                    with tracer.start_as_current_span("agent.PolicySelfEvalCritic") as critic_span:
                        critic_span.set_attribute(
                            "policy.requires_hitl",
                            bool(plan_res.get("requires_hitl", False)),
                        )

                if plan_res.get("status") != "ok":
                    response_text = (
                        f"Restock PO blocked for {sku_id}: {plan_res.get('message', '')} "
                        f"{plan_res.get('recovery_instructions', '')}"
                    ).strip()
                else:
                    plan = plan_res["plan"]
                    with tracer.start_as_current_span("agent.ActionAndUiAgent"):
                        exec_res = await _invoke_guarded_tool_async(
                            execute_approved_retail_action,
                            {
                                "action_type": "restock_po",
                                "target_id": sku_id,
                                "amount": plan["estimated_amount_usd"],
                                "quantity": qty,
                                "reason": plan["reason"],
                                "human_approved": False,
                                "db_path": db_path_str,
                            },
                            agent_name="ActionAndUiAgent",
                            session_id=session_id,
                            state=turn_state,
                        )

                    if exec_res.get("status") == "pending_approval":
                        pending_approval = exec_res
                        surfaces.append(build_a2ui_approval_surface(exec_res))
                        token = exec_res.get("approval_token", "")
                        response_text = (
                            f"Restock PO for {qty} units of {sku_id} ({plan['sku_name']}, "
                            f"${exec_res['amount_usd']:.2f}) is paused for human-in-the-loop "
                            f"(HITL) approval. Approval token: {token}. "
                            "Please Approve or Reject this purchase order."
                        )
                    elif exec_res.get("status") == "executed":
                        response_text = (
                            f"Restock PO executed for {qty} units of {sku_id} "
                            f"(${exec_res['amount_usd']:.2f}). "
                            f"Audit log ID: {exec_res.get('audit_log_id')}."
                        )
                        surfaces.append(
                            build_a2ui_status_surface(
                                "action_executed_card",
                                f"Restock PO Executed: {sku_id}",
                                exec_res,
                                surface_id=f"executed-{sku_id}",
                            )
                        )
                    else:
                        response_text = (
                            f"Restock PO could not execute for {sku_id}: "
                            f"{exec_res.get('message', '')}"
                        )

        elif is_order_lookup and any([order_id, customer_id, customer_email]):
            with tracer.start_as_current_span("agent.LookupAgent"):
                lookup_res = await _invoke_guarded_tool_async(
                    lookup_order_and_customer,
                    {
                        "order_id": order_id,
                        "customer_email": customer_email,
                        "customer_id": customer_id,
                        "db_path": db_path_str,
                    },
                    agent_name="LookupAgent",
                    session_id=session_id,
                    state=turn_state,
                )

            if lookup_res.get("status") != "ok":
                response_text = (
                    f"Order lookup failed: {lookup_res.get('message', '')} "
                    f"{lookup_res.get('recovery_instructions', '')}"
                ).strip()
            else:
                orders = lookup_res.get("orders") or []
                lines: List[str] = []
                safe_orders: List[Dict[str, Any]] = []
                for order in orders:
                    lines.append(
                        f"Order {order['order_id']} ({order['customer_name']}, "
                        f"{order['customer_id']}): {order['quantity']}x "
                        f"{order.get('sku_name') or order['sku_id']} ({order['sku_id']}) "
                        f"— ${order['total_amount']:.2f}, status={order['status']}, "
                        f"date={order['order_date']} (return window: "
                        f"{order['return_window_days']} days)."
                    )
                    safe_orders.append(
                        {
                            "order_id": order["order_id"],
                            "customer_id": order["customer_id"],
                            "customer_name": order["customer_name"],
                            "store_id": order["store_id"],
                            "sku_id": order["sku_id"],
                            "sku_name": order.get("sku_name"),
                            "quantity": order["quantity"],
                            "total_amount": order["total_amount"],
                            "status": order["status"],
                            "order_date": order["order_date"],
                            "return_window_days": order["return_window_days"],
                        }
                    )
                response_text = "\n".join(lines)
                surfaces.append(
                    build_a2ui_status_surface(
                        "order_status_card",
                        f"Order Summary ({orders[0]['order_id']})",
                        {"match_count": len(safe_orders), "orders": safe_orders},
                        surface_id=f"order-{orders[0]['order_id']}",
                    )
                )

        elif is_inventory_lookup:
            only_low = any(kw in lower_msg for kw in ("low", "critical", "reorder", "shortage"))
            with tracer.start_as_current_span("agent.LookupAgent"):
                inv_res = await _invoke_guarded_tool_async(
                    get_store_inventory_status,
                    {
                        "sku_id": sku_id,
                        "store_id": store_id,
                        "only_low_stock": only_low,
                        "db_path": db_path_str,
                    },
                    agent_name="LookupAgent",
                    session_id=session_id,
                    state=turn_state,
                )

            if inv_res.get("status") != "ok":
                response_text = (
                    f"Inventory lookup failed: {inv_res.get('message', '')} "
                    f"{inv_res.get('recovery_instructions', '')}"
                ).strip()
            else:
                items = inv_res.get("items") or []
                header = (
                    f"Inventory status ({inv_res['total_skus']} SKUs, "
                    f"{inv_res['low_stock_count']} low/critical):"
                )
                item_lines = [
                    (
                        f"- {item['sku_id']} ({item['name']}, {item['store_id']}): "
                        f"{item['on_hand']} on hand / reorder {item['reorder_point']} "
                        f"[{item['stock_status']}], margin {item['gross_margin_pct']:.1f}%, "
                        f"recommended PO: {item['recommended_reorder_qty']} units."
                    )
                    for item in items
                ]
                response_text = "\n".join([header, *item_lines])
                surfaces.append(
                    build_a2ui_status_surface(
                        "inventory_status_card",
                        f"Store Inventory ({store_id or sku_id or 'All Stores'})",
                        {
                            "total_skus": inv_res["total_skus"],
                            "low_stock_count": inv_res["low_stock_count"],
                            "critical_stock_count": inv_res["critical_stock_count"],
                            "items": items,
                        },
                        surface_id=f"inventory-{store_id or sku_id or 'all'}",
                    )
                )
        else:
            response_text = (
                "Northstar Retail Ops Assistant is ready. Ask me to look up an order "
                "(e.g., NS-ORD-5001), check store inventory (e.g., low stock at STORE-SEA-01), "
                "or plan/execute a policy-validated refund (HITL required > $100.00) or "
                "restock PO (HITL required >= 50 units or > $1,000.00)."
            )

        # Step 2: Run SelfEvalPolicyCritic via after_model_callback for PII & HITL compliance.
        candidate_llm_response = LlmResponse(
            content=types.Content(
                role="model",
                parts=[types.Part.from_text(text=response_text)],
            )
        )
        remediated = after_model_callback(callback_ctx, candidate_llm_response)
        if remediated is not None:
            response_text = _extract_llm_response_text(remediated)

        turn_span.set_attribute("turn.has_pending_approval", pending_approval is not None)
        turn_span.set_attribute("turn.surfaces_count", len(surfaces))

        # Step 3: Non-blocking background memory consolidation (PII-scrubbed).
        memory_consolidator.schedule_consolidation(
            session_id=session_id,
            user_id=user_id,
            transcript_text=f"User: {message}\nAssistant: {response_text}",
            fact_type="turn_summary",
        )

        return {
            "session_id": session_id,
            "response": response_text,
            "pending_approval": pending_approval,
            "surfaces": surfaces,
            "trace_id": trace_id,
            "execution_mode": "offline_deterministic",
        }


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------
def _resolve_cors_origins() -> List[str]:
    env_origins = os.getenv("NORTHSTAR_CORS_ORIGINS", "").strip()
    if not env_origins:
        return list(DEFAULT_CORS_ORIGINS)
    return [origin.strip() for origin in env_origins.split(",") if origin.strip()]


def _ensure_runtime(
    fastapi_app: FastAPI,
    *,
    db_path: Optional[Union[str, Path]],
    session_db_path: Optional[Union[str, Path]],
    enable_tracing: bool,
    in_memory_tracing: bool,
) -> Tuple[Any, Any, AsyncMemoryConsolidator, Path]:
    """Lazily initialize logging, tracing, seeded SQLite DB, and ADK Runner once."""
    if getattr(fastapi_app.state, "initialized", False):
        return (
            fastapi_app.state.runner,
            fastapi_app.state.session_service,
            fastapi_app.state.memory_consolidator,
            fastapi_app.state.db_path,
        )

    configure_logging(os.getenv("NORTHSTAR_LOG_LEVEL", "INFO"))
    if enable_tracing:
        configure_tracing(
            service_name=os.getenv("OTEL_SERVICE_NAME", "northstar-retail-agent"),
            in_memory=in_memory_tracing,
        )

    resolved_db_path = get_db_path(db_path)
    resolved_session_db_path = get_sessions_db_path(session_db_path)
    seed_database(resolved_db_path)
    _enable_sqlite_wal(resolved_db_path)

    runner, session_service, memory_consolidator = create_runner(
        session_db_path=resolved_session_db_path,
        memory_db_path=resolved_db_path,
        app_name=DEFAULT_APP_NAME,
    )

    fastapi_app.state.db_path = resolved_db_path
    fastapi_app.state.session_db_path = resolved_session_db_path
    fastapi_app.state.runner = runner
    fastapi_app.state.session_service = session_service
    fastapi_app.state.memory_consolidator = memory_consolidator
    fastapi_app.state.initialized = True

    logger.info(
        "northstar_server_initialized",
        db_path=str(resolved_db_path),
        session_db_path=str(resolved_session_db_path),
    )
    return runner, session_service, memory_consolidator, resolved_db_path


def create_app(
    *,
    db_path: Optional[Union[str, Path]] = None,
    session_db_path: Optional[Union[str, Path]] = None,
    enable_tracing: bool = True,
    in_memory_tracing: bool = True,
) -> FastAPI:
    """Build and configure the Northstar Retail Ops Agent FastAPI application."""

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI) -> AsyncGenerator[None, None]:
        _ensure_runtime(
            fastapi_app,
            db_path=db_path,
            session_db_path=session_db_path,
            enable_tracing=enable_tracing,
            in_memory_tracing=in_memory_tracing,
        )
        yield
        consolidator: Optional[AsyncMemoryConsolidator] = getattr(
            fastapi_app.state, "memory_consolidator", None
        )
        if consolidator is not None and consolidator.pending_count > 0:
            await consolidator.await_pending()

    fastapi_app = FastAPI(
        title="Northstar Retail Ops Agent",
        description=(
            "Multi-agent retail support and store operations API powered by "
            "Google ADK, OpenTelemetry, HITL approval gates, and A2UI surfaces."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )

    fastapi_app.add_middleware(
        CORSMiddleware,
        allow_origins=_resolve_cors_origins(),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _get_runtime() -> Tuple[Any, Any, AsyncMemoryConsolidator, Path]:
        return _ensure_runtime(
            fastapi_app,
            db_path=db_path,
            session_db_path=session_db_path,
            enable_tracing=enable_tracing,
            in_memory_tracing=in_memory_tracing,
        )

    async def _execute_chat(
        *,
        message: str,
        session_id: Optional[str],
        user_id: str,
        mode: Optional[str],
    ) -> Dict[str, Any]:
        runner, session_service, memory_consolidator, resolved_db = _get_runtime()
        resolved_session_id = (session_id or "").strip() or f"sess-{uuid.uuid4().hex[:10]}"
        requested_mode = (mode or os.getenv("NORTHSTAR_EXECUTION_MODE", "")).strip().lower()
        api_key = get_google_api_key(required=False)
        vertex_enabled = is_vertex_ai_configured()
        has_live_auth = bool(api_key) or vertex_enabled

        use_offline = requested_mode == "offline" or (
            requested_mode != "live" and not has_live_auth
        )
        if use_offline:
            return await _run_offline_turn(
                message=message,
                session_id=resolved_session_id,
                user_id=user_id,
                db_path=resolved_db,
                memory_consolidator=memory_consolidator,
            )

        if not has_live_auth:
            raise HTTPException(
                status_code=503,
                detail=(
                    "Live mode requested but neither GOOGLE_API_KEY nor Vertex AI "
                    "(GOOGLE_GENAI_USE_VERTEXAI=TRUE + GOOGLE_CLOUD_PROJECT) is configured. "
                    "Configure credentials or use mode='offline'."
                ),
            )

        try:
            result = await run_agent_turn(
                runner,
                session_service,
                memory_consolidator,
                user_id=user_id,
                session_id=resolved_session_id,
                message=message,
                app_name=DEFAULT_APP_NAME,
            )
        except genai_errors.APIError as exc:
            raise HTTPException(
                status_code=502,
                detail=(
                    f"Upstream Gemini API error ({exc.code} {exc.status}): "
                    f"{exc.message or str(exc)}"
                ),
            ) from exc
        result["execution_mode"] = "adk_live"
        return result

    ui_index_path = Path(__file__).resolve().parent / "ui" / "index.html"

    @fastapi_app.get("/", response_class=HTMLResponse, include_in_schema=False)
    async def serve_ui() -> HTMLResponse:
        """Serve the lightweight A2UI-driven Northstar Retail Ops web interface."""
        if not ui_index_path.is_file():
            raise HTTPException(status_code=404, detail="Web UI asset not found.")
        return HTMLResponse(content=ui_index_path.read_text(encoding="utf-8"))

    @fastapi_app.get("/healthz")
    async def healthz() -> Dict[str, Any]:
        """Return service health, strategic model routing config, and secret backend metadata."""
        return {
            "status": "ok",
            "service": "northstar-retail-agent",
            "models": get_model_config(),
            "secret_backend": describe_secret_source(),
            "vertex_ai": {
                "enabled": is_vertex_ai_configured(),
                "project": (
                    os.getenv("GOOGLE_CLOUD_PROJECT", "").strip()
                    or os.getenv("GCP_PROJECT_ID", "").strip()
                    or None
                ),
                "location": os.getenv("GOOGLE_CLOUD_LOCATION", "").strip() or None,
            },
        }

    @fastapi_app.post("/api/chat", response_model=ChatResponse)
    async def chat_endpoint(payload: ChatRequest) -> ChatResponse:
        """Process one operator turn via ADK Runner or offline deterministic fallback."""
        result = await _execute_chat(
            message=payload.message,
            session_id=payload.session_id,
            user_id=payload.user_id,
            mode=payload.mode,
        )
        return ChatResponse(
            session_id=result["session_id"],
            response=result["response"],
            pending_approval=result.get("pending_approval"),
            surfaces=result.get("surfaces") or [],
            trace_id=result.get("trace_id", ""),
            execution_mode=result.get("execution_mode", "offline_deterministic"),
        )

    @fastapi_app.get("/api/chat/stream")
    async def chat_stream_endpoint(
        request: Request,
        message: str = Query(..., min_length=1),
        session_id: Optional[str] = Query(default=None),
        user_id: str = Query(default="ops-operator"),
        mode: Optional[str] = Query(default=None),
    ) -> StreamingResponse:
        """Stream turn lifecycle status and final agent response via Server-Sent Events (SSE)."""
        resolved_session_id = (session_id or "").strip() or f"sess-{uuid.uuid4().hex[:10]}"

        async def _event_stream() -> AsyncGenerator[str, None]:
            start_evt = {
                "stage": "started",
                "session_id": resolved_session_id,
                "user_id": user_id,
            }
            yield f"event: status\ndata: {json.dumps(start_evt)}\n\n"

            if await request.is_disconnected():
                return

            result = await _execute_chat(
                message=message,
                session_id=resolved_session_id,
                user_id=user_id,
                mode=mode,
            )
            yield f"event: response\ndata: {json.dumps(result)}\n\n"
            done_evt = {
                "stage": "completed",
                "session_id": result["session_id"],
                "trace_id": result.get("trace_id", ""),
            }
            yield f"event: done\ndata: {json.dumps(done_evt)}\n\n"

        return StreamingResponse(_event_stream(), media_type="text/event-stream")

    @fastapi_app.get("/api/approvals")
    async def get_approvals(
        status: Optional[str] = Query(
            default="pending",
            description="Filter by status ('pending', 'executed', 'rejected', or 'all').",
        ),
    ) -> Dict[str, Any]:
        """List persisted HITL approval records from SQLite."""
        _, _, _, resolved_db = _get_runtime()
        status_filter = None if (status is None or status.lower() == "all") else status
        approvals = await asyncio.to_thread(
            list_pending_approvals,
            status=status_filter,
            db_path=str(resolved_db),
        )
        surfaces = [
            build_a2ui_approval_surface(
                {
                    "approval_token": item.get("approval_token"),
                    "action_type": item.get("action_type"),
                    "target_id": item.get("target_id"),
                    "amount_usd": item.get("amount_usd"),
                    "quantity": item.get("quantity"),
                    "action_summary": item.get("action_summary"),
                    "message": item.get("reason") or item.get("action_summary") or "",
                    "requires_hitl": True,
                }
            )
            for item in approvals
            if item.get("status") == "pending"
        ]
        return {"approvals": approvals, "count": len(approvals), "surfaces": surfaces}

    @fastapi_app.post("/api/approvals/{approval_token}/approve")
    async def approve_action_endpoint(
        approval_token: str,
        body: Optional[ApprovalDecisionRequest] = None,
    ) -> Dict[str, Any]:
        """Approve a pending HITL token and execute the underlying retail write."""
        _, _, memory_consolidator, resolved_db = _get_runtime()
        reviewer_note = body.reviewer_note if body is not None else ""
        tracer = get_tracer("northstar_agent.hitl")

        with tracer.start_as_current_span("hitl.approve") as span:
            span.set_attribute("hitl.approval_token", approval_token)
            result = await asyncio.to_thread(
                approve_pending_action,
                approval_token,
                reviewer_note=reviewer_note,
                db_path=str(resolved_db),
            )
            if result.get("status") == "error":
                span.set_status(Status(StatusCode.ERROR, str(result.get("message", ""))))
                error_code = result.get("error_code")
                if error_code == "APPROVAL_TOKEN_NOT_FOUND":
                    raise HTTPException(status_code=404, detail=result)
                if error_code == "APPROVAL_ALREADY_DECIDED":
                    raise HTTPException(status_code=409, detail=result)
                raise HTTPException(status_code=400, detail=result)

            span.set_attribute("hitl.audit_log_id", int(result.get("audit_log_id") or 0))
            if body is not None and body.session_id:
                memory_consolidator.schedule_consolidation(
                    session_id=body.session_id,
                    user_id=body.user_id,
                    transcript_text=(
                        f"HITL Approved {approval_token}: {result.get('action_summary', '')}"
                    ),
                    fact_type="hitl_decision",
                )
            if result.get("status") == "executed":
                result["surface"] = build_a2ui_status_surface(
                    "action_executed_card",
                    f"Approved & Executed: {result.get('target_id', approval_token)}",
                    dict(result),
                    surface_id=f"executed-{approval_token}",
                )
            return result

    @fastapi_app.post("/api/approvals/{approval_token}/reject")
    async def reject_action_endpoint(
        approval_token: str,
        body: Optional[ApprovalDecisionRequest] = None,
    ) -> Dict[str, Any]:
        """Reject a pending HITL token without mutating orders or inventory."""
        _, _, memory_consolidator, resolved_db = _get_runtime()
        reviewer_note = body.reviewer_note if body is not None else ""
        tracer = get_tracer("northstar_agent.hitl")

        with tracer.start_as_current_span("hitl.reject") as span:
            span.set_attribute("hitl.approval_token", approval_token)
            result = await asyncio.to_thread(
                reject_pending_action,
                approval_token,
                reviewer_note=reviewer_note,
                db_path=str(resolved_db),
            )
            if result.get("status") == "error":
                span.set_status(Status(StatusCode.ERROR, str(result.get("message", ""))))
                error_code = result.get("error_code")
                if error_code == "APPROVAL_TOKEN_NOT_FOUND":
                    raise HTTPException(status_code=404, detail=result)
                if error_code == "APPROVAL_ALREADY_DECIDED":
                    raise HTTPException(status_code=409, detail=result)
                raise HTTPException(status_code=400, detail=result)

            if body is not None and body.session_id:
                memory_consolidator.schedule_consolidation(
                    session_id=body.session_id,
                    user_id=body.user_id,
                    transcript_text=(
                        f"HITL Rejected {approval_token}: {result.get('action_summary', '')}"
                    ),
                    fact_type="hitl_decision",
                )
            if result.get("status") == "rejected":
                result["surface"] = build_a2ui_status_surface(
                    "action_rejected_card",
                    f"Action Rejected: {result.get('target_id', approval_token)}",
                    {
                        "approval_token": approval_token,
                        "action_type": result.get("action_type"),
                        "target_id": result.get("target_id"),
                        "status": "rejected",
                        "message": result.get("message"),
                    },
                    surface_id=f"rejected-{approval_token}",
                )
            return result

    @fastapi_app.get("/api/sessions/{session_id}/memory")
    async def get_session_memory(
        session_id: str,
        limit: int = Query(default=20, ge=1, le=100),
    ) -> Dict[str, Any]:
        """Return PII-scrubbed consolidated memory facts for a session."""
        _, _, memory_consolidator, _ = _get_runtime()
        if memory_consolidator.pending_count > 0:
            await memory_consolidator.await_pending()
        facts = await asyncio.to_thread(
            memory_consolidator.fetch_recent_facts,
            session_id=session_id,
            limit=limit,
        )
        return {
            "session_id": session_id,
            "facts": facts,
            "count": len(facts),
        }

    return fastapi_app


app: FastAPI = create_app()

__all__ = [
    "ApprovalDecisionRequest",
    "ChatRequest",
    "ChatResponse",
    "DEFAULT_CORS_ORIGINS",
    "app",
    "create_app",
]
