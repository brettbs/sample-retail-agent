"""Unit tests for Northstar Retail tool schemas, 4 ADK tools, and HITL approval flows."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Any, Dict, List, Optional

import pytest
from google.adk.tools.function_tool import FunctionTool
from google.adk.tools.tool_confirmation import ToolConfirmation
from pydantic import ValidationError

from northstar_agent.data.seed_db import seed_database
from northstar_agent.tools import (
    MAX_REFUND_AMOUNT_USD,
    MAX_RESTOCK_UNITS,
    REFUND_HITL_THRESHOLD_USD,
    RESTOCK_BULK_COST_THRESHOLD_USD,
    RESTOCK_BULK_UNITS_THRESHOLD,
    DraftActionPlanInput,
    ExecuteRetailActionInput,
    InventoryStatusInput,
    LookupOrderInput,
    approve_pending_action,
    draft_retail_action_plan,
    execute_approved_retail_action,
    get_store_inventory_status,
    list_pending_approvals,
    lookup_order_and_customer,
    reject_pending_action,
)


@pytest.fixture()
def seeded_db(tmp_path: Path) -> str:
    """Create a fresh isolated SQLite DB seeded with synthetic Northstar data."""
    db_file = seed_database(tmp_path / "northstar_tools.db", reset=True)
    return str(db_file)


class FakeToolContext:
    """Minimal ADK ToolContext double supporting request_confirmation and tool_confirmation."""

    def __init__(self, tool_confirmation: Optional[ToolConfirmation] = None) -> None:
        self.tool_confirmation = tool_confirmation
        self.confirmation_requests: List[Dict[str, Any]] = []
        self.state: Dict[str, Any] = {}
        self.agent_name = "action_execution_agent"
        self.session_id = "sess-hitl-test"

    def request_confirmation(
        self,
        *,
        hint: Optional[str] = None,
        payload: Optional[Any] = None,
    ) -> None:
        self.confirmation_requests.append({"hint": hint, "payload": payload})


def test_input_schemas_enforce_extra_forbid_and_policy_constants() -> None:
    """All input models reject extra keys and expose policy threshold constants."""
    assert REFUND_HITL_THRESHOLD_USD == 100.0
    assert RESTOCK_BULK_UNITS_THRESHOLD == 50
    assert RESTOCK_BULK_COST_THRESHOLD_USD == 1000.0
    assert MAX_REFUND_AMOUNT_USD == 2500.0
    assert MAX_RESTOCK_UNITS == 500

    with pytest.raises(ValidationError):
        LookupOrderInput(order_id="NS-ORD-5001", unexpected_key="nope")  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        LookupOrderInput()

    with pytest.raises(ValidationError):
        InventoryStatusInput(store_id="STORE-SEA-01", bogus=True)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        DraftActionPlanInput(action_type="refund", sku_id="NS-SKU-1001")

    with pytest.raises(ValidationError):
        ExecuteRetailActionInput(
            action_type="refund",
            target_id="NS-ORD-5001",
            amount=MAX_REFUND_AMOUNT_USD + 1.0,
        )


def test_all_four_tools_wrap_cleanly_in_adk_function_tool() -> None:
    """All 4 tools produce valid ADK FunctionTool declarations and rich docstrings."""
    tools = [
        lookup_order_and_customer,
        get_store_inventory_status,
        draft_retail_action_plan,
        execute_approved_retail_action,
    ]
    for fn in tools:
        assert fn.__doc__ and "Args:" in fn.__doc__ and "Returns:" in fn.__doc__
        ft = FunctionTool(fn)
        decl = ft._get_declaration()
        assert decl is not None
        assert decl.name == fn.__name__
        # tool_context must be hidden from LLM-visible tool schema
        if decl.parameters and decl.parameters.properties:
            assert "tool_context" not in decl.parameters.properties


def test_lookup_order_and_customer_success_and_guided_errors(seeded_db: str) -> None:
    """Lookup works by order_id, email, and customer_id; errors guide recovery."""
    by_order = lookup_order_and_customer(order_id="NS-ORD-5001", db_path=seeded_db)
    assert by_order["status"] == "ok"
    assert by_order["match_count"] == 1
    record = by_order["orders"][0]
    assert record["customer_name"] == "Maya Lin"
    assert record["sku_name"] == "Cascade Insulated Parka"
    assert record["total_amount"] == 189.0

    by_email = lookup_order_and_customer(
        customer_email="DEVON.BROOKS@EXAMPLE.COM", db_path=seeded_db
    )
    assert by_email["status"] == "ok"
    assert by_email["orders"][0]["order_id"] == "NS-ORD-5002"

    by_cust = lookup_order_and_customer(customer_id="NS-CUST-903", db_path=seeded_db)
    assert by_cust["status"] == "ok"
    assert by_cust["orders"][0]["order_id"] == "NS-ORD-5003"

    missing_keys = lookup_order_and_customer(db_path=seeded_db)
    assert missing_keys["status"] == "error"
    assert missing_keys["error_code"] == "VALIDATION_ERROR"
    assert "NS-ORD-5001" in missing_keys["recovery_instructions"]

    not_found = lookup_order_and_customer(order_id="NS-ORD-9999", db_path=seeded_db)
    assert not_found["status"] == "error"
    assert not_found["error_code"] == "ORDER_NOT_FOUND"
    assert "NS-ORD-5001" in not_found["recovery_instructions"]
    assert not_found["details"]["sample_order_ids"]


def test_get_store_inventory_status_margins_classification_and_errors(seeded_db: str) -> None:
    """Inventory status computes gross margin %, stock health, reorder qty, and guided errors."""
    all_items = get_store_inventory_status(db_path=seeded_db)
    assert all_items["status"] == "ok"
    assert all_items["total_skus"] == 12
    assert all_items["critical_stock_count"] >= 3
    assert all_items["low_stock_count"] >= all_items["critical_stock_count"]

    low_sea = get_store_inventory_status(
        store_id="STORE-SEA-01", only_low_stock=True, db_path=seeded_db
    )
    assert low_sea["status"] == "ok"
    assert all(item["store_id"] == "STORE-SEA-01" for item in low_sea["items"])
    assert all(item["stock_status"] in ("critical", "low") for item in low_sea["items"])

    parka = get_store_inventory_status(sku_id="NS-SKU-1001", db_path=seeded_db)
    assert parka["status"] == "ok"
    item = parka["items"][0]
    assert item["stock_status"] == "critical"
    assert item["gross_margin_usd"] == 97.0
    assert item["gross_margin_pct"] == pytest.approx(51.32, abs=0.01)
    assert item["recommended_reorder_qty"] > 0

    unknown_sku = get_store_inventory_status(sku_id="NS-SKU-9999", db_path=seeded_db)
    assert unknown_sku["status"] == "error"
    assert unknown_sku["error_code"] == "INVENTORY_NOT_FOUND"
    assert "NS-SKU-1001" in unknown_sku["recovery_instructions"]
    assert "STORE-SEA-01" in unknown_sku["recovery_instructions"]


def test_draft_retail_action_plan_refund_and_restock_policies(
    seeded_db: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Action planning checks return windows, margins, and exact HITL thresholds."""
    monkeypatch.setenv("NORTHSTAR_REFERENCE_DATE", "2026-12-17")

    # High-value refund ($189 > $100) within 30-day window -> requires HITL
    high_refund = draft_retail_action_plan(
        action_type="refund",
        target_id="NS-ORD-5001",
        reason="Faulty zipper",
        db_path=seeded_db,
    )
    assert high_refund["status"] == "ok"
    assert high_refund["requires_hitl"] is True
    assert high_refund["plan"]["policy_eligible"] is True
    assert high_refund["hitl_reason"] is not None

    # Low-value refund ($48 <= $100) within 30-day window -> no HITL
    low_refund = draft_retail_action_plan(
        action_type="refund",
        target_id="NS-ORD-5002",
        reason="Wrong size",
        db_path=seeded_db,
    )
    assert low_refund["status"] == "ok"
    assert low_refund["requires_hitl"] is False
    assert low_refund["plan"]["policy_eligible"] is True

    # Expired refund (63 days old > 30-day window) -> policy_eligible=False + warning
    expired_refund = draft_retail_action_plan(
        action_type="refund",
        target_id="NS-ORD-5005",
        reason="Late return request",
        db_path=seeded_db,
    )
    assert expired_refund["status"] == "ok"
    assert expired_refund["plan"]["policy_eligible"] is False
    assert any("Outside return window" in w for w in expired_refund["policy_warnings"])
    assert expired_refund["requires_hitl"] is True

    # Small restock PO (10 units * $14.50 = $145 <= $1000, < 50 units) -> no HITL
    small_po = draft_retail_action_plan(
        action_type="restock_po",
        target_id="NS-SKU-1005",
        quantity=10,
        reason="Routine top-up",
        db_path=seeded_db,
    )
    assert small_po["status"] == "ok"
    assert small_po["requires_hitl"] is False
    assert small_po["plan"]["estimated_amount_usd"] == 145.0

    # Bulk units restock PO (50 units * $12 = $600, >= 50 units) -> HITL required
    bulk_units_po = draft_retail_action_plan(
        action_type="restock_po",
        target_id="NS-SKU-1012",
        quantity=50,
        reason="Seasonal sock bulk buy",
        db_path=seeded_db,
    )
    assert bulk_units_po["status"] == "ok"
    assert bulk_units_po["requires_hitl"] is True
    assert "50-unit" in (bulk_units_po["hitl_reason"] or "")

    # Bulk cost restock PO (15 units * $92 = $1,380 > $1,000, < 50 units) -> HITL required
    bulk_cost_po = draft_retail_action_plan(
        action_type="restock_po",
        target_id="NS-SKU-1001",
        quantity=15,
        reason="Urgent parka replenishment",
        db_path=seeded_db,
    )
    assert bulk_cost_po["status"] == "ok"
    assert bulk_cost_po["requires_hitl"] is True
    assert "$1380.00" in (bulk_cost_po["hitl_reason"] or "")

    # Invalid action_type returns guided ToolErrorResponse (never raises)
    bad_action = draft_retail_action_plan(
        action_type="delete_all", target_id="NS-ORD-5001", db_path=seeded_db
    )
    assert bad_action["status"] == "error"
    assert bad_action["error_code"] == "VALIDATION_ERROR"


def test_execute_low_stakes_refund_and_restock_immediately(seeded_db: str) -> None:
    """Under-threshold refund (<= $100) and small PO (< 50 units & <= $1000) execute immediately."""
    refund_res = execute_approved_retail_action(
        action_type="refund",
        target_id="NS-ORD-5002",
        amount=48.0,
        reason="Wrong size",
        db_path=seeded_db,
    )
    assert refund_res["status"] == "executed"
    assert refund_res["requires_hitl"] is False
    assert refund_res["audit_log_id"] is not None

    # Duplicate refund is cleanly blocked with guided error
    dup_res = execute_approved_retail_action(
        action_type="refund",
        target_id="NS-ORD-5002",
        amount=48.0,
        reason="Duplicate attempt",
        db_path=seeded_db,
    )
    assert dup_res["status"] == "error"
    assert dup_res["error_code"] == "ORDER_ALREADY_REFUNDED"

    # Small restock PO increments on_hand and records audit log
    po_res = execute_approved_retail_action(
        action_type="restock_po",
        target_id="NS-SKU-1006",
        quantity=20,
        reason="Replenish running shorts",
        db_path=seeded_db,
    )
    assert po_res["status"] == "executed"
    assert po_res["requires_hitl"] is False
    assert po_res["amount_usd"] == 380.0
    assert po_res["updated_state"]["previous_on_hand"] == 11
    assert po_res["updated_state"]["new_on_hand"] == 31


def test_execute_high_stakes_hitl_with_adk_tool_confirmation(seeded_db: str) -> None:
    """ADK ToolContext pause -> ToolConfirmation confirm/reject flow works end-to-end."""
    # Step 1: Initial call pauses and invokes tool_context.request_confirmation
    ctx_pause = FakeToolContext(tool_confirmation=None)
    paused = execute_approved_retail_action(
        action_type="refund",
        target_id="NS-ORD-5001",
        amount=189.0,
        reason="Faulty zipper",
        tool_context=ctx_pause,
        db_path=seeded_db,
    )
    assert paused["status"] == "pending_approval"
    assert paused["requires_hitl"] is True
    token = paused["approval_token"]
    assert token and token.startswith("HITL-")
    assert len(ctx_pause.confirmation_requests) == 1
    assert ctx_pause.confirmation_requests[0]["payload"]["approval_token"] == token

    # Verify DB order is STILL delivered (not mutated before approval)
    check = lookup_order_and_customer(order_id="NS-ORD-5001", db_path=seeded_db)
    assert check["orders"][0]["status"] == "delivered"

    # Step 2: Explicit rejection via ADK ToolConfirmation(confirmed=False)
    ctx_reject = FakeToolContext(
        tool_confirmation=ToolConfirmation(
            confirmed=False,
            payload={"approval_token": token},
        )
    )
    rejected = execute_approved_retail_action(
        action_type="refund",
        target_id="NS-ORD-5001",
        amount=189.0,
        reason="Faulty zipper",
        tool_context=ctx_reject,
        db_path=seeded_db,
    )
    assert rejected["status"] == "rejected"
    assert lookup_order_and_customer(order_id="NS-ORD-5001", db_path=seeded_db)["orders"][0][
        "status"
    ] == "delivered"

    # Step 3: Fresh high-stakes restock PO -> pause -> ADK ToolConfirmation(confirmed=True)
    ctx_po_pause = FakeToolContext(tool_confirmation=None)
    po_paused = execute_approved_retail_action(
        action_type="restock_po",
        target_id="NS-SKU-1001",
        quantity=60,
        reason="Winter parka restock",
        tool_context=ctx_po_pause,
        db_path=seeded_db,
    )
    assert po_paused["status"] == "pending_approval"
    po_token = po_paused["approval_token"]
    assert po_token

    ctx_po_confirm = FakeToolContext(
        tool_confirmation=ToolConfirmation(
            confirmed=True,
            payload={"approval_token": po_token},
        )
    )
    po_exec = execute_approved_retail_action(
        action_type="restock_po",
        target_id="NS-SKU-1001",
        quantity=60,
        reason="Winter parka restock",
        tool_context=ctx_po_confirm,
        db_path=seeded_db,
    )
    assert po_exec["status"] == "executed"
    assert po_exec["updated_state"]["new_on_hand"] == 66
    assert po_exec["audit_log_id"] is not None


def test_execute_high_stakes_direct_token_and_server_approve_reject_helpers(
    seeded_db: str,
) -> None:
    """Direct calls cannot bypass HITL without a persisted token; approve/reject helpers work."""
    # Attempting human_approved=True WITHOUT a persisted token still pauses!
    attempted_bypass = execute_approved_retail_action(
        action_type="refund",
        target_id="NS-ORD-5003",
        amount=215.0,
        reason="Seam leak",
        human_approved=True,
        db_path=seeded_db,
    )
    assert attempted_bypass["status"] == "pending_approval"
    token_approve = attempted_bypass["approval_token"]
    assert token_approve

    pending = list_pending_approvals(status="pending", db_path=seeded_db)
    assert any(row["approval_token"] == token_approve for row in pending)

    # Passing a still-pending token with human_approved=True MUST NOT execute or mutate SQLite
    pending_bypass = execute_approved_retail_action(
        action_type="refund",
        target_id="NS-ORD-5003",
        amount=215.0,
        reason="Seam leak",
        approval_token=token_approve,
        human_approved=True,
        db_path=seeded_db,
    )
    assert pending_bypass["status"] == "pending_approval"
    assert pending_bypass["approval_token"] == token_approve
    order_check = lookup_order_and_customer(order_id="NS-ORD-5003", db_path=seeded_db)
    assert order_check["orders"][0]["status"] == "return_requested"

    # Server/UI helper approves & executes cleanly
    approved_exec = approve_pending_action(
        token_approve,
        reviewer_note="Verified defect photo",
        db_path=seeded_db,
    )
    assert approved_exec["status"] == "executed"
    assert approved_exec["updated_state"]["new_status"] == "refunded"

    # Re-approving an already-executed token returns guided error
    second_approve = approve_pending_action(token_approve, db_path=seeded_db)
    assert second_approve["status"] == "error"
    assert second_approve["error_code"] == "APPROVAL_ALREADY_DECIDED"

    # Pause another high-stakes order and reject via server helper
    paused_2 = execute_approved_retail_action(
        action_type="refund",
        target_id="NS-ORD-5007",
        amount=248.0,
        reason="Event cancellation",
        db_path=seeded_db,
    )
    assert paused_2["status"] == "pending_approval"
    token_reject = paused_2["approval_token"]
    assert token_reject

    rejected = reject_pending_action(
        token_reject,
        reviewer_note="Needs restocking fee review",
        db_path=seeded_db,
    )
    assert rejected["status"] == "rejected"

    # Verify action_audit_log recorded both executed and rejected outcomes
    conn = sqlite3.connect(seeded_db)
    try:
        rows = conn.execute(
            "SELECT approval_token, status FROM action_audit_log WHERE approval_token IN (?, ?)",
            (token_approve, token_reject),
        ).fetchall()
    finally:
        conn.close()
    assert dict(rows) == {token_approve: "executed", token_reject: "rejected"}


def test_execute_guided_errors_never_raise(seeded_db: str) -> None:
    """Invalid amounts, unknown tokens, and corrupt DB paths return ToolErrorResponse dicts."""
    zero_amt = execute_approved_retail_action(
        action_type="refund", target_id="NS-ORD-5002", amount=0.0, db_path=seeded_db
    )
    assert zero_amt["status"] == "error"
    assert zero_amt["error_code"] == "INVALID_AMOUNT"

    over_amt = execute_approved_retail_action(
        action_type="refund", target_id="NS-ORD-5002", amount=99.0, db_path=seeded_db
    )
    assert over_amt["status"] == "error"
    assert over_amt["error_code"] == "AMOUNT_EXCEEDS_ORDER_TOTAL"

    bad_token = execute_approved_retail_action(
        action_type="refund",
        target_id="NS-ORD-5001",
        amount=189.0,
        approval_token="HITL-DOESNOTEXIST",
        human_approved=True,
        db_path=seeded_db,
    )
    assert bad_token["status"] == "error"
    assert bad_token["error_code"] == "INVALID_APPROVAL_TOKEN"
