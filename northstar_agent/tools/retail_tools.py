"""Northstar Retail domain tools with Pydantic validation, guided errors, and HITL gating."""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from pydantic import ValidationError

from northstar_agent.data.seed_db import get_db_path, seed_database
from northstar_agent.tools.schemas import (
    MAX_REFUND_AMOUNT_USD,
    MAX_RESTOCK_UNITS,
    MIN_GROSS_MARGIN_PCT,
    REFUND_HITL_THRESHOLD_USD,
    RESTOCK_BULK_COST_THRESHOLD_USD,
    RESTOCK_BULK_UNITS_THRESHOLD,
    DraftActionPlanInput,
    DraftActionPlanOutput,
    ExecuteRetailActionInput,
    ExecuteRetailActionOutput,
    InventoryStatusInput,
    InventoryStatusOutput,
    LookupOrderInput,
    LookupOrderOutput,
    OrderCustomerRecord,
    RetailActionPlan,
    SkuInventoryRecord,
    ToolErrorResponse,
)

logger = logging.getLogger(__name__)


def _utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def _reference_date() -> date:
    """Resolve the reference date for return-window calculations."""
    override = os.getenv("NORTHSTAR_REFERENCE_DATE", "").strip()
    if override:
        try:
            return date.fromisoformat(override)
        except ValueError:
            logger.warning("Ignoring invalid NORTHSTAR_REFERENCE_DATE=%s", override)
    return datetime.now(timezone.utc).date()


def _error_response(
    error_code: str,
    message: str,
    recovery_instructions: str,
    *,
    retryable: bool = True,
    details: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Build a validated ``ToolErrorResponse`` dictionary."""
    return ToolErrorResponse(
        error_code=error_code,
        message=message,
        recovery_instructions=recovery_instructions,
        retryable=retryable,
        details=details or {},
    ).model_dump()


def _open_connection(db_path: Optional[Union[str, Path]] = None) -> sqlite3.Connection:
    """Open a SQLite connection, lazily seeding synthetic data if the DB file does not exist."""
    resolved = get_db_path(db_path)
    if not resolved.exists():
        seed_database(resolved)
    conn = sqlite3.connect(str(resolved))
    conn.row_factory = sqlite3.Row
    return conn


def _classify_stock_status(on_hand: int, reorder_point: int) -> Tuple[str, int]:
    """Classify inventory health and compute recommended replenishment quantity."""
    critical_cutoff = max(1, int(reorder_point * 0.35))
    if on_hand == 0 or on_hand <= critical_cutoff:
        recommended_qty = max(reorder_point * 2 - on_hand, reorder_point)
        return "critical", recommended_qty
    if on_hand <= reorder_point:
        recommended_qty = max(reorder_point * 2 - on_hand, reorder_point)
        return "low", recommended_qty
    return "healthy", 0


def _compute_margin(unit_cost: float, retail_price: float) -> Tuple[float, float]:
    """Return ``(gross_margin_usd, gross_margin_pct)`` rounded to 2 decimal places."""
    margin_usd = round(retail_price - unit_cost, 2)
    margin_pct = round((margin_usd / retail_price) * 100.0, 2) if retail_price > 0 else 0.0
    return margin_usd, margin_pct


def is_high_stakes_action(
    action_type: str,
    amount: float,
    quantity: int,
) -> Tuple[bool, Optional[str]]:
    """Determine whether a retail write action crosses HITL approval thresholds.

    Args:
        action_type: Either ``"refund"`` or ``"restock_po"``.
        amount: Dollar amount in USD (refund amount or purchase order total cost).
        quantity: Number of units affected by the action.

    Returns:
        Tuple of ``(requires_hitl, hitl_reason)``.
    """
    if action_type == "refund" and amount > REFUND_HITL_THRESHOLD_USD:
        return (
            True,
            (
                f"Refund amount ${amount:.2f} exceeds the "
                f"${REFUND_HITL_THRESHOLD_USD:.2f} human approval threshold."
            ),
        )
    if action_type == "restock_po":
        reasons: List[str] = []
        if quantity >= RESTOCK_BULK_UNITS_THRESHOLD:
            reasons.append(
                f"quantity ({quantity} units) meets or exceeds the "
                f"{RESTOCK_BULK_UNITS_THRESHOLD}-unit bulk threshold"
            )
        if amount > RESTOCK_BULK_COST_THRESHOLD_USD:
            reasons.append(
                f"total PO cost (${amount:.2f}) exceeds the "
                f"${RESTOCK_BULK_COST_THRESHOLD_USD:.2f} bulk cost threshold"
            )
        if reasons:
            return True, "Restock PO requires human approval because " + " and ".join(reasons) + "."
    return False, None


def _sample_ids(conn: sqlite3.Connection, table: str, column: str, limit: int = 5) -> List[str]:
    """Fetch a few sample identifiers for guided error recovery messages."""
    try:
        rows = conn.execute(
            f"SELECT {column} FROM {table} ORDER BY {column} ASC LIMIT ?",
            (limit,),
        ).fetchall()
        return [str(row[0]) for row in rows]
    except sqlite3.Error:
        return []


def _create_pending_approval(
    conn: sqlite3.Connection,
    *,
    action_type: str,
    target_id: str,
    amount_usd: float,
    quantity: int,
    reason: str,
) -> str:
    """Insert a new ``pending_approvals`` row and return its generated token."""
    token = f"HITL-{uuid.uuid4().hex[:10].upper()}"
    conn.execute(
        """
        INSERT INTO pending_approvals (
            approval_token, action_type, target_id, requested_amount,
            requested_quantity, reason, status, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, 'pending', ?)
        """,
        (
            token,
            action_type,
            target_id,
            round(amount_usd, 2),
            int(quantity),
            reason,
            _utc_now_iso(),
        ),
    )
    conn.commit()
    return token


def _execute_db_write(
    conn: sqlite3.Connection,
    *,
    action_type: str,
    target_id: str,
    amount_usd: float,
    quantity: int,
    reason: str,
    requires_hitl: bool,
    approval_token: Optional[str] = None,
    reviewer_note: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute the validated retail write inside SQLite and append an audit log entry."""
    now_iso = _utc_now_iso()
    updated_state: Dict[str, Any]

    if action_type == "refund":
        row = conn.execute(
            "SELECT order_id, status, total_amount, sku_id, store_id, quantity "
            "FROM orders WHERE order_id = ?",
            (target_id,),
        ).fetchone()
        if row is None:
            return _error_response(
                "ORDER_NOT_FOUND",
                f"Order '{target_id}' was not found during refund execution.",
                "Verify the order ID using lookup_order_and_customer before retrying.",
                details={"target_id": target_id},
            )
        if row["status"] == "refunded":
            return _error_response(
                "ORDER_ALREADY_REFUNDED",
                f"Order '{target_id}' has already been refunded.",
                "Do not issue a duplicate refund; inform the operator that the order is refunded.",
                retryable=False,
                details={"order_id": target_id, "current_status": "refunded"},
            )
        previous_status = str(row["status"])
        conn.execute(
            "UPDATE orders SET status = 'refunded' WHERE order_id = ?",
            (target_id,),
        )
        updated_state = {
            "order_id": target_id,
            "previous_status": previous_status,
            "new_status": "refunded",
            "refunded_amount_usd": round(amount_usd, 2),
        }
        action_summary = (
            f"Refunded ${amount_usd:.2f} for order {target_id} "
            f"(status: {previous_status} -> refunded)."
        )
    else:
        row = conn.execute(
            "SELECT sku_id, name, store_id, on_hand, unit_cost, supplier_name "
            "FROM skus WHERE sku_id = ?",
            (target_id,),
        ).fetchone()
        if row is None:
            return _error_response(
                "SKU_NOT_FOUND",
                f"SKU '{target_id}' was not found during restock PO execution.",
                "Verify the SKU ID using get_store_inventory_status before retrying.",
                details={"target_id": target_id},
            )
        previous_on_hand = int(row["on_hand"])
        new_on_hand = previous_on_hand + int(quantity)
        conn.execute(
            "UPDATE skus SET on_hand = ?, updated_at = ? WHERE sku_id = ?",
            (new_on_hand, now_iso, target_id),
        )
        updated_state = {
            "sku_id": target_id,
            "sku_name": str(row["name"]),
            "store_id": str(row["store_id"]),
            "previous_on_hand": previous_on_hand,
            "added_quantity": int(quantity),
            "new_on_hand": new_on_hand,
            "po_total_cost_usd": round(amount_usd, 2),
        }
        action_summary = (
            f"Placed restock PO for {quantity} units of {target_id} ({row['name']}) "
            f"totaling ${amount_usd:.2f} (on_hand: {previous_on_hand} -> {new_on_hand})."
        )

    audit_payload = {
        "action_type": action_type,
        "target_id": target_id,
        "amount_usd": round(amount_usd, 2),
        "quantity": int(quantity),
        "reason": reason,
        "requires_hitl": requires_hitl,
        "reviewer_note": reviewer_note or "",
        "updated_state": updated_state,
    }
    cursor = conn.execute(
        """
        INSERT INTO action_audit_log (
            action_type, target_id, payload_json, approval_token, status, executed_at
        ) VALUES (?, ?, ?, ?, 'executed', ?)
        """,
        (
            action_type,
            target_id,
            json.dumps(audit_payload, sort_keys=True),
            approval_token,
            now_iso,
        ),
    )
    audit_log_id = int(cursor.lastrowid) if cursor.lastrowid is not None else None

    if approval_token:
        conn.execute(
            """
            UPDATE pending_approvals
            SET status = 'executed',
                decided_at = COALESCE(decided_at, ?),
                reviewer_note = COALESCE(NULLIF(?, ''), reviewer_note)
            WHERE approval_token = ?
            """,
            (now_iso, reviewer_note or "", approval_token),
        )

    conn.commit()
    return ExecuteRetailActionOutput(
        status="executed",
        action_type=action_type,  # type: ignore[arg-type]
        target_id=target_id,
        amount_usd=round(amount_usd, 2),
        quantity=int(quantity),
        requires_hitl=requires_hitl,
        approval_token=approval_token,
        audit_log_id=audit_log_id,
        action_summary=action_summary,
        message=f"Action executed successfully. {action_summary}",
        updated_state=updated_state,
    ).model_dump()


# ---------------------------------------------------------------------------
# Tool 1: lookup_order_and_customer (read-only)
# ---------------------------------------------------------------------------
def lookup_order_and_customer(
    order_id: Optional[str] = None,
    customer_email: Optional[str] = None,
    customer_id: Optional[str] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Look up Northstar Retail order and customer details from SQLite (read-only).

    Purpose:
        Retrieves full order metadata, return-window terms, SKU name, and customer
        contact information by ``order_id``, ``customer_email``, or ``customer_id``.
        Always call this before drafting a refund plan so policy checks use authoritative
        order dates, amounts, and fulfillment status.

    Args:
        order_id: Optional exact Northstar order ID matching ``NS-ORD-XXXX``
            (for example, ``"NS-ORD-5001"``).
        customer_email: Optional customer email address matched case-insensitively
            (for example, ``"maya.lin@example.com"``).
        customer_id: Optional exact Northstar customer ID matching ``NS-CUST-XXX``
            (for example, ``"NS-CUST-901"``).
        db_path: Optional path to a SQLite database file. Defaults to
            ``NORTHSTAR_DB_PATH`` or ``data/northstar.db``.

    Returns:
        Dict[str, Any]:
            On success (``status == "ok"``)::

                {
                    "status": "ok",
                    "match_count": int,
                    "orders": [
                        {
                            "order_id": str,
                            "customer_id": str,
                            "customer_name": str,
                            "customer_email": str,
                            "customer_phone": str,
                            "shipping_address": str,
                            "payment_card_ref": str,
                            "store_id": str,
                            "sku_id": str,
                            "sku_name": str | None,
                            "quantity": int,
                            "total_amount": float,
                            "status": str,
                            "order_date": str,
                            "return_window_days": int,
                            "notes": str,
                        }
                    ],
                }

            On failure (``status == "error"``)::

                {
                    "status": "error",
                    "error_code": str,
                    "message": str,
                    "recovery_instructions": str,
                    "retryable": bool,
                    "details": dict,
                }

    Failure Modes and Recovery:
        - ``VALIDATION_ERROR``: Returned when none of ``order_id``, ``customer_email``,
          or ``customer_id`` is provided, or when a key has an invalid type. Retry with
          at least one valid lookup key.
        - ``ORDER_NOT_FOUND``: Returned when no rows match the supplied lookup filters.
          Inspect ``recovery_instructions`` and ``details["sample_order_ids"]`` for valid
          ID formats and ask the operator to verify the order or customer identifier.
        - ``DATABASE_ERROR``: Returned on SQLite I/O or schema errors; verify DB path
          and seed status.
    """
    try:
        validated = LookupOrderInput(
            order_id=order_id,
            customer_email=customer_email,
            customer_id=customer_id,
        )
    except ValidationError as exc:
        return _error_response(
            "VALIDATION_ERROR",
            "Invalid lookup_order_and_customer arguments.",
            (
                "Provide at least one non-empty lookup key: order_id (e.g., 'NS-ORD-5001'), "
                "customer_email (e.g., 'maya.lin@example.com'), or customer_id "
                "(e.g., 'NS-CUST-901')."
            ),
            details={"validation_errors": exc.errors()},
        )

    clauses: List[str] = []
    params: List[Any] = []
    if validated.order_id:
        clauses.append("UPPER(o.order_id) = UPPER(?)")
        params.append(validated.order_id)
    if validated.customer_email:
        clauses.append("LOWER(o.customer_email) = LOWER(?)")
        params.append(validated.customer_email)
    if validated.customer_id:
        clauses.append("UPPER(o.customer_id) = UPPER(?)")
        params.append(validated.customer_id)

    sql = (
        "SELECT o.order_id, o.customer_id, o.customer_name, o.customer_email, "
        "o.customer_phone, o.shipping_address, o.payment_card_ref, o.store_id, "
        "o.sku_id, s.name AS sku_name, o.quantity, o.total_amount, o.status, "
        "o.order_date, o.return_window_days, o.notes "
        "FROM orders o "
        "LEFT JOIN skus s ON s.sku_id = o.sku_id "
        f"WHERE {' AND '.join(clauses)} "
        "ORDER BY o.order_date DESC, o.order_id ASC"
    )

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _open_connection(db_path)
        rows = conn.execute(sql, params).fetchall()
        if not rows:
            samples = _sample_ids(conn, "orders", "order_id", limit=5)
            sample_hint = ", ".join(samples) if samples else "NS-ORD-5001"
            return _error_response(
                "ORDER_NOT_FOUND",
                "No orders matched the provided lookup criteria.",
                (
                    "Double-check the order_id (format 'NS-ORD-XXXX'), customer_email, "
                    f"or customer_id (format 'NS-CUST-XXX'). Valid sample order IDs: "
                    f"{sample_hint}."
                ),
                details={
                    "query": validated.model_dump(exclude_none=True),
                    "sample_order_ids": samples,
                },
            )

        records = [
            OrderCustomerRecord(
                order_id=str(row["order_id"]),
                customer_id=str(row["customer_id"]),
                customer_name=str(row["customer_name"]),
                customer_email=str(row["customer_email"]),
                customer_phone=str(row["customer_phone"]),
                shipping_address=str(row["shipping_address"]),
                payment_card_ref=str(row["payment_card_ref"]),
                store_id=str(row["store_id"]),
                sku_id=str(row["sku_id"]),
                sku_name=str(row["sku_name"]) if row["sku_name"] is not None else None,
                quantity=int(row["quantity"]),
                total_amount=float(row["total_amount"]),
                status=str(row["status"]),
                order_date=str(row["order_date"]),
                return_window_days=int(row["return_window_days"]),
                notes=str(row["notes"]),
            )
            for row in rows
        ]
        return LookupOrderOutput(match_count=len(records), orders=records).model_dump()
    except sqlite3.Error as exc:
        logger.error("SQLite error in lookup_order_and_customer: %s", exc)
        return _error_response(
            "DATABASE_ERROR",
            f"Database query failed: {exc}",
            "Confirm the SQLite database path is readable and initialized via seed_database().",
            retryable=True,
        )
    except Exception as exc:  # pragma: no cover - defensive safety net
        logger.exception("Unexpected error in lookup_order_and_customer")
        return _error_response(
            "INTERNAL_TOOL_ERROR",
            f"Unexpected tool failure: {exc}",
            "Retry the lookup with explicit order_id or contact operations support.",
            retryable=False,
        )
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# Tool 2: get_store_inventory_status (read-only)
# ---------------------------------------------------------------------------
def get_store_inventory_status(
    sku_id: Optional[str] = None,
    store_id: Optional[str] = None,
    only_low_stock: bool = False,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Query store SKU inventory, gross margin, and reorder recommendations (read-only).

    Purpose:
        Retrieves on-hand inventory levels, reorder thresholds, supplier lead times,
        computed gross margin percentages, stock health classifications
        (``"critical"``, ``"low"``, or ``"healthy"``), and recommended reorder quantities
        across Northstar Retail stores.

    Args:
        sku_id: Optional exact Northstar SKU ID matching ``NS-SKU-XXXX``
            (for example, ``"NS-SKU-1001"``).
        store_id: Optional store identifier matching ``STORE-XXX-NN``
            (for example, ``"STORE-SEA-01"``, ``"STORE-DEN-02"``, ``"STORE-AUS-03"``).
        only_low_stock: When ``True``, filters the returned list to SKUs whose
            ``on_hand`` is at or below ``reorder_point`` (status ``"critical"`` or
            ``"low"``). Defaults to ``False``.
        db_path: Optional path to a SQLite database file. Defaults to
            ``NORTHSTAR_DB_PATH`` or ``data/northstar.db``.

    Returns:
        Dict[str, Any]:
            On success (``status == "ok"``)::

                {
                    "status": "ok",
                    "total_skus": int,
                    "low_stock_count": int,
                    "critical_stock_count": int,
                    "items": [
                        {
                            "sku_id": str,
                            "name": str,
                            "category": str,
                            "store_id": str,
                            "unit_cost": float,
                            "retail_price": float,
                            "gross_margin_usd": float,
                            "gross_margin_pct": float,
                            "on_hand": int,
                            "reorder_point": int,
                            "stock_status": "critical" | "low" | "healthy",
                            "recommended_reorder_qty": int,
                            "supplier_name": str,
                            "lead_time_days": int,
                            "updated_at": str,
                        }
                    ],
                }

            On failure (``status == "error"``): structured ``ToolErrorResponse`` dict.

    Failure Modes and Recovery:
        - ``VALIDATION_ERROR``: Returned on invalid argument types. Retry with valid
          string IDs and boolean ``only_low_stock``.
        - ``INVENTORY_NOT_FOUND``: Returned when an unknown ``sku_id`` or ``store_id``
          produces zero rows. Use the sample SKU IDs and valid store IDs listed in
          ``recovery_instructions`` to retry.
        - ``DATABASE_ERROR``: Returned on SQLite errors.
    """
    try:
        validated = InventoryStatusInput(
            sku_id=sku_id,
            store_id=store_id,
            only_low_stock=only_low_stock,
        )
    except ValidationError as exc:
        return _error_response(
            "VALIDATION_ERROR",
            "Invalid get_store_inventory_status arguments.",
            (
                "Pass optional string filters sku_id (e.g., 'NS-SKU-1001'), store_id "
                "(e.g., 'STORE-SEA-01'), and boolean only_low_stock."
            ),
            details={"validation_errors": exc.errors()},
        )

    clauses: List[str] = []
    params: List[Any] = []
    if validated.sku_id:
        clauses.append("UPPER(sku_id) = UPPER(?)")
        params.append(validated.sku_id)
    if validated.store_id:
        clauses.append("UPPER(store_id) = UPPER(?)")
        params.append(validated.store_id)

    where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = (
        "SELECT sku_id, name, category, store_id, unit_cost, retail_price, "
        "on_hand, reorder_point, supplier_name, lead_time_days, updated_at "
        f"FROM skus {where_sql} ORDER BY sku_id ASC"
    )

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _open_connection(db_path)
        rows = conn.execute(sql, params).fetchall()
        if not rows:
            sample_skus = _sample_ids(conn, "skus", "sku_id", limit=5)
            store_rows = conn.execute(
                "SELECT DISTINCT store_id FROM skus ORDER BY store_id ASC"
            ).fetchall()
            valid_stores = [str(r[0]) for r in store_rows]
            return _error_response(
                "INVENTORY_NOT_FOUND",
                "No SKUs matched the requested inventory filter.",
                (
                    f"Verify sku_id (samples: {', '.join(sample_skus)}) and store_id "
                    f"(valid stores: {', '.join(valid_stores)}), or call with no filters "
                    "to list all store inventory."
                ),
                details={
                    "query": validated.model_dump(exclude_none=True),
                    "sample_sku_ids": sample_skus,
                    "valid_store_ids": valid_stores,
                },
            )

        items: List[SkuInventoryRecord] = []
        low_count = 0
        critical_count = 0
        for row in rows:
            unit_cost = float(row["unit_cost"])
            retail_price = float(row["retail_price"])
            on_hand = int(row["on_hand"])
            reorder_point = int(row["reorder_point"])
            margin_usd, margin_pct = _compute_margin(unit_cost, retail_price)
            stock_status, recommended_qty = _classify_stock_status(on_hand, reorder_point)

            if validated.only_low_stock and stock_status == "healthy":
                continue
            if stock_status == "critical":
                critical_count += 1
                low_count += 1
            elif stock_status == "low":
                low_count += 1

            items.append(
                SkuInventoryRecord(
                    sku_id=str(row["sku_id"]),
                    name=str(row["name"]),
                    category=str(row["category"]),
                    store_id=str(row["store_id"]),
                    unit_cost=unit_cost,
                    retail_price=retail_price,
                    gross_margin_usd=margin_usd,
                    gross_margin_pct=margin_pct,
                    on_hand=on_hand,
                    reorder_point=reorder_point,
                    stock_status=stock_status,  # type: ignore[arg-type]
                    recommended_reorder_qty=recommended_qty,
                    supplier_name=str(row["supplier_name"]),
                    lead_time_days=int(row["lead_time_days"]),
                    updated_at=str(row["updated_at"]),
                )
            )

        return InventoryStatusOutput(
            total_skus=len(items),
            low_stock_count=low_count,
            critical_stock_count=critical_count,
            items=items,
        ).model_dump()
    except sqlite3.Error as exc:
        logger.error("SQLite error in get_store_inventory_status: %s", exc)
        return _error_response(
            "DATABASE_ERROR",
            f"Inventory query failed: {exc}",
            "Confirm the SQLite database path is readable and initialized via seed_database().",
            retryable=True,
        )
    except Exception as exc:  # pragma: no cover - defensive safety net
        logger.exception("Unexpected error in get_store_inventory_status")
        return _error_response(
            "INTERNAL_TOOL_ERROR",
            f"Unexpected tool failure: {exc}",
            "Retry without optional filters to verify store inventory connectivity.",
            retryable=False,
        )
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# Tool 3: draft_retail_action_plan (read-only policy & margin evaluator)
# ---------------------------------------------------------------------------
def draft_retail_action_plan(
    action_type: str,
    target_id: str,
    quantity: int = 1,
    reason: str = "",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate retail policy, margin impact, and HITL thresholds for a proposed action.

    Purpose:
        Read-only planning helper that validates a proposed ``"refund"`` or
        ``"restock_po"`` against Northstar Retail policy BEFORE any write is attempted.
        Checks return-window eligibility, gross margin impact, hard guardrail caps, and
        whether human-in-the-loop (HITL) approval is required.

    Args:
        action_type: Action category to plan. Must be ``"refund"`` or ``"restock_po"``.
        target_id: Exact ``order_id`` (e.g., ``"NS-ORD-5001"``) when ``action_type``
            is ``"refund"``, or exact ``sku_id`` (e.g., ``"NS-SKU-1001"``) when
            ``action_type`` is ``"restock_po"``.
        quantity: Number of units for the action (1 to 500). Used as the purchase order
            unit count for ``"restock_po"``; defaults to ``1``.
        reason: Concise operational justification for the refund or replenishment PO.
        db_path: Optional path to a SQLite database file. Defaults to
            ``NORTHSTAR_DB_PATH`` or ``data/northstar.db``.

    Returns:
        Dict[str, Any]:
            On success (``status == "ok"``)::

                {
                    "status": "ok",
                    "plan": {
                        "action_type": "refund" | "restock_po",
                        "target_id": str,
                        "store_id": str,
                        "sku_id": str,
                        "sku_name": str,
                        "quantity": int,
                        "estimated_amount_usd": float,
                        "unit_cost_usd": float,
                        "retail_price_usd": float,
                        "gross_margin_pct": float,
                        "margin_impact_usd": float,
                        "policy_eligible": bool,
                        "policy_checks": list[str],
                        "policy_warnings": list[str],
                        "requires_hitl": bool,
                        "hitl_reason": str | None,
                        "recommended_next_step": str,
                        "reason": str,
                    },
                    "requires_hitl": bool,
                    "hitl_reason": str | None,
                    "policy_checks": list[str],
                    "policy_warnings": list[str],
                }

            On failure (``status == "error"``): structured ``ToolErrorResponse`` dict.

    Failure Modes and Recovery:
        - ``VALIDATION_ERROR``: Returned when ``action_type`` is not ``"refund"`` or
          ``"restock_po"``, ``target_id`` is empty, or ``quantity`` is outside ``1..500``.
          Retry with corrected values.
        - ``ORDER_NOT_FOUND`` / ``SKU_NOT_FOUND``: Returned when ``target_id`` does not
          exist in SQLite. Call ``lookup_order_and_customer`` or
          ``get_store_inventory_status`` to obtain a valid ID.
        - ``DATABASE_ERROR``: Returned on SQLite query errors.
    """
    try:
        if action_type == "refund":
            validated = DraftActionPlanInput(
                action_type=action_type,
                order_id=target_id,
                quantity=quantity,
                reason=reason,
            )
        elif action_type == "restock_po":
            validated = DraftActionPlanInput(
                action_type=action_type,
                sku_id=target_id,
                quantity=quantity,
                reason=reason,
            )
        else:
            validated = DraftActionPlanInput(
                action_type=action_type,  # type: ignore[arg-type]
                order_id=target_id,
                quantity=quantity,
                reason=reason,
            )
    except ValidationError as exc:
        return _error_response(
            "VALIDATION_ERROR",
            "Invalid draft_retail_action_plan arguments.",
            (
                "Use action_type='refund' with target_id='NS-ORD-XXXX' or "
                "action_type='restock_po' with target_id='NS-SKU-XXXX' and "
                f"quantity between 1 and {MAX_RESTOCK_UNITS}."
            ),
            details={"validation_errors": exc.errors()},
        )

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _open_connection(db_path)

        if validated.action_type == "refund":
            row = conn.execute(
                """
                SELECT o.order_id, o.store_id, o.sku_id, o.quantity, o.total_amount,
                       o.status, o.order_date, o.return_window_days,
                       s.name AS sku_name, s.unit_cost, s.retail_price
                FROM orders o
                LEFT JOIN skus s ON s.sku_id = o.sku_id
                WHERE UPPER(o.order_id) = UPPER(?)
                """,
                (validated.order_id,),
            ).fetchone()
            if row is None:
                samples = _sample_ids(conn, "orders", "order_id", limit=5)
                return _error_response(
                    "ORDER_NOT_FOUND",
                    f"Order '{validated.order_id}' does not exist.",
                    (
                        "Call lookup_order_and_customer first to confirm the order ID. "
                        f"Valid sample order IDs: {', '.join(samples)}."
                    ),
                    details={"target_id": validated.order_id, "sample_order_ids": samples},
                )

            order_id_exact = str(row["order_id"])
            total_amount = round(float(row["total_amount"]), 2)
            order_qty = int(row["quantity"])
            order_status = str(row["status"])
            order_date_str = str(row["order_date"])
            return_window_days = int(row["return_window_days"])
            unit_cost = float(row["unit_cost"]) if row["unit_cost"] is not None else 0.0
            retail_price = float(row["retail_price"]) if row["retail_price"] is not None else 0.0
            sku_name = str(row["sku_name"]) if row["sku_name"] is not None else str(row["sku_id"])

            _, gross_margin_pct = _compute_margin(unit_cost, retail_price)
            margin_impact_usd = round(-(total_amount - unit_cost * order_qty), 2)

            ref_date = _reference_date()
            parsed_order_date = date.fromisoformat(order_date_str)
            days_since_order = max(0, (ref_date - parsed_order_date).days)
            within_window = days_since_order <= return_window_days

            policy_checks: List[str] = []
            policy_warnings: List[str] = []
            policy_eligible = True

            if order_status == "refunded":
                policy_eligible = False
                policy_warnings.append("Order is already refunded; duplicate refunds are blocked.")
            elif order_status in ("delivered", "return_requested"):
                policy_checks.append(
                    f"Order status '{order_status}' is eligible for return/refund processing."
                )
            else:
                policy_warnings.append(
                    f"Order status is '{order_status}' (not yet delivered); verify shipment "
                    "cancellation before issuing refund."
                )

            if within_window:
                policy_checks.append(
                    f"Within return window ({days_since_order} days elapsed <= "
                    f"{return_window_days}-day policy)."
                )
            else:
                policy_eligible = False
                policy_warnings.append(
                    f"Outside return window: {days_since_order} days since order date "
                    f"{order_date_str} exceeds the {return_window_days}-day limit."
                )

            if total_amount > MAX_REFUND_AMOUNT_USD:
                policy_eligible = False
                policy_warnings.append(
                    f"Refund amount ${total_amount:.2f} exceeds hard cap "
                    f"${MAX_REFUND_AMOUNT_USD:.2f}."
                )
            else:
                policy_checks.append(
                    f"Refund amount ${total_amount:.2f} is within hard cap "
                    f"(${MAX_REFUND_AMOUNT_USD:.2f})."
                )

            policy_checks.append(
                f"Estimated gross margin impact: ${margin_impact_usd:.2f} "
                f"(SKU gross margin {gross_margin_pct:.1f}%)."
            )

            requires_hitl, hitl_reason = is_high_stakes_action(
                "refund", total_amount, order_qty
            )
            if requires_hitl:
                policy_checks.append(
                    f"HITL required: refund ${total_amount:.2f} > "
                    f"${REFUND_HITL_THRESHOLD_USD:.2f} threshold."
                )
                next_step = (
                    "Call execute_approved_retail_action to create a pending HITL approval "
                    "request and pause for human operator sign-off."
                    if policy_eligible
                    else (
                        "Do not auto-refund; inform the operator of the policy warning and "
                        "escalate for manager exception review."
                    )
                )
            else:
                policy_checks.append(
                    f"Under HITL threshold (${total_amount:.2f} <= "
                    f"${REFUND_HITL_THRESHOLD_USD:.2f}); eligible for autonomous execution."
                )
                next_step = (
                    "Proceed to execute_approved_retail_action with the verified order_id and "
                    "refund amount."
                    if policy_eligible
                    else "Resolve policy warnings before attempting refund execution."
                )

            plan = RetailActionPlan(
                action_type="refund",
                target_id=order_id_exact,
                store_id=str(row["store_id"]),
                sku_id=str(row["sku_id"]),
                sku_name=sku_name,
                quantity=order_qty,
                estimated_amount_usd=total_amount,
                unit_cost_usd=unit_cost,
                retail_price_usd=retail_price,
                gross_margin_pct=gross_margin_pct,
                margin_impact_usd=margin_impact_usd,
                policy_eligible=policy_eligible,
                policy_checks=policy_checks,
                policy_warnings=policy_warnings,
                requires_hitl=requires_hitl,
                hitl_reason=hitl_reason,
                recommended_next_step=next_step,
                reason=validated.reason or "Customer refund request",
            )
            return DraftActionPlanOutput(
                plan=plan,
                requires_hitl=requires_hitl,
                hitl_reason=hitl_reason,
                policy_checks=policy_checks,
                policy_warnings=policy_warnings,
            ).model_dump()

        # action_type == "restock_po"
        sku_row = conn.execute(
            """
            SELECT sku_id, name, store_id, unit_cost, retail_price,
                   on_hand, reorder_point, supplier_name, lead_time_days
            FROM skus
            WHERE UPPER(sku_id) = UPPER(?)
            """,
            (validated.sku_id,),
        ).fetchone()
        if sku_row is None:
            samples = _sample_ids(conn, "skus", "sku_id", limit=5)
            return _error_response(
                "SKU_NOT_FOUND",
                f"SKU '{validated.sku_id}' does not exist.",
                (
                    "Call get_store_inventory_status first to confirm the SKU ID. "
                    f"Valid sample SKU IDs: {', '.join(samples)}."
                ),
                details={"target_id": validated.sku_id, "sample_sku_ids": samples},
            )

        sku_id_exact = str(sku_row["sku_id"])
        unit_cost = float(sku_row["unit_cost"])
        retail_price = float(sku_row["retail_price"])
        on_hand = int(sku_row["on_hand"])
        reorder_point = int(sku_row["reorder_point"])
        qty = int(validated.quantity)
        total_cost = round(unit_cost * qty, 2)
        margin_usd, gross_margin_pct = _compute_margin(unit_cost, retail_price)
        projected_profit_usd = round(margin_usd * qty, 2)

        policy_checks = [
            f"PO cost calculation: {qty} units x ${unit_cost:.2f}/unit = ${total_cost:.2f}.",
            f"Current stock: {on_hand} on hand vs reorder point {reorder_point} "
            f"(post-PO stock: {on_hand + qty}).",
            f"Projected gross profit on sell-through: ${projected_profit_usd:.2f} "
            f"({gross_margin_pct:.1f}% gross margin).",
        ]
        policy_warnings = []
        policy_eligible = True

        if gross_margin_pct < MIN_GROSS_MARGIN_PCT:
            policy_eligible = False
            policy_warnings.append(
                f"SKU gross margin ({gross_margin_pct:.1f}%) is below the "
                f"{MIN_GROSS_MARGIN_PCT:.1f}% margin protection floor."
            )
        else:
            policy_checks.append(
                f"Margin protection passed ({gross_margin_pct:.1f}% >= "
                f"{MIN_GROSS_MARGIN_PCT:.1f}% floor)."
            )

        if on_hand > reorder_point:
            policy_warnings.append(
                f"SKU is currently healthy ({on_hand} > reorder point {reorder_point}); "
                "confirm replenishment demand before ordering."
            )

        requires_hitl, hitl_reason = is_high_stakes_action("restock_po", total_cost, qty)
        if requires_hitl:
            policy_checks.append(f"HITL required: {hitl_reason}")
            next_step = (
                "Call execute_approved_retail_action to create a pending HITL approval "
                "request and wait for human operator sign-off."
            )
        else:
            policy_checks.append(
                f"Within autonomous PO threshold ({qty} < {RESTOCK_BULK_UNITS_THRESHOLD} units "
                f"and ${total_cost:.2f} <= ${RESTOCK_BULK_COST_THRESHOLD_USD:.2f})."
            )
            next_step = (
                "Proceed to execute_approved_retail_action to submit the restock PO."
                if policy_eligible
                else "Resolve margin protection warnings before placing PO."
            )

        plan = RetailActionPlan(
            action_type="restock_po",
            target_id=sku_id_exact,
            store_id=str(sku_row["store_id"]),
            sku_id=sku_id_exact,
            sku_name=str(sku_row["name"]),
            quantity=qty,
            estimated_amount_usd=total_cost,
            unit_cost_usd=unit_cost,
            retail_price_usd=retail_price,
            gross_margin_pct=gross_margin_pct,
            margin_impact_usd=projected_profit_usd,
            policy_eligible=policy_eligible,
            policy_checks=policy_checks,
            policy_warnings=policy_warnings,
            requires_hitl=requires_hitl,
            hitl_reason=hitl_reason,
            recommended_next_step=next_step,
            reason=validated.reason or f"Inventory replenishment for {sku_id_exact}",
        )
        return DraftActionPlanOutput(
            plan=plan,
            requires_hitl=requires_hitl,
            hitl_reason=hitl_reason,
            policy_checks=policy_checks,
            policy_warnings=policy_warnings,
        ).model_dump()
    except sqlite3.Error as exc:
        logger.error("SQLite error in draft_retail_action_plan: %s", exc)
        return _error_response(
            "DATABASE_ERROR",
            f"Action plan evaluation failed: {exc}",
            "Confirm the SQLite database path is readable and initialized via seed_database().",
            retryable=True,
        )
    except Exception as exc:  # pragma: no cover - defensive safety net
        logger.exception("Unexpected error in draft_retail_action_plan")
        return _error_response(
            "INTERNAL_TOOL_ERROR",
            f"Unexpected tool failure: {exc}",
            "Retry draft_retail_action_plan with verified target_id and action_type.",
            retryable=False,
        )
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# Tool 4: execute_approved_retail_action (HITL-gated write tool)
# ---------------------------------------------------------------------------
def execute_approved_retail_action(
    action_type: str,
    target_id: str,
    amount: float = 0.0,
    quantity: int = 1,
    reason: str = "",
    approval_token: Optional[str] = None,
    human_approved: bool = False,
    tool_context: Optional[Any] = None,
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Execute a refund or restock purchase order with mandatory HITL gating.

    Purpose:
        Performs state-mutating retail writes against SQLite (marking an order
        ``'refunded'`` or incrementing SKU ``on_hand`` inventory) and records an
        immutable entry in ``action_audit_log``. High-stakes actions (refunds strictly
        greater than $100.00, or restock POs of >= 50 units or > $1,000.00 total cost)
        CANNOT execute without explicit human-in-the-loop (HITL) approval via either
        ADK ``ToolConfirmation`` or a persisted ``pending_approvals`` approval token.

    Args:
        action_type: Write action to execute. Must be ``"refund"`` or ``"restock_po"``.
        target_id: Exact ``order_id`` (for ``"refund"``) or ``sku_id`` (for
            ``"restock_po"``).
        amount: Refund amount in USD (must be > 0 and <= order total for ``"refund"``)
            or restock PO cost in USD (if ``0.0`` for ``"restock_po"``, computed from
            ``unit_cost * quantity``).
        quantity: Number of units to restock (1 to 500) or refunded item count.
        reason: Business justification recorded in ``pending_approvals`` and
            ``action_audit_log``.
        approval_token: Optional HITL token (``"HITL-..."``) issued during a previous
            pause when resuming an approved high-stakes action.
        human_approved: Set ``True`` only when resuming with explicit human sign-off
            paired with a valid ``approval_token``. Ignored without a persisted token.
        tool_context: Optional ADK ``ToolContext`` injected automatically by Google ADK
            to invoke ``request_confirmation()`` and inspect ``tool_confirmation``.
        db_path: Optional path to a SQLite database file. Defaults to
            ``NORTHSTAR_DB_PATH`` or ``data/northstar.db``.

    Returns:
        Dict[str, Any]:
            On execution (``status == "executed"``), HITL pause
            (``status == "pending_approval"``), or rejection (``status == "rejected"``)::

                {
                    "status": "executed" | "pending_approval" | "rejected",
                    "action_type": "refund" | "restock_po",
                    "target_id": str,
                    "amount_usd": float,
                    "quantity": int,
                    "requires_hitl": bool,
                    "approval_token": str | None,
                    "audit_log_id": int | None,
                    "action_summary": str,
                    "message": str,
                    "updated_state": dict,
                }

            On failure (``status == "error"``): structured ``ToolErrorResponse`` dict.

    Failure Modes and Recovery:
        - ``VALIDATION_ERROR``: Returned on invalid schema inputs or hard-cap breaches
          (refund > $2,500.00 or restock > 500 units). Adjust arguments and retry.
        - ``INVALID_AMOUNT`` / ``AMOUNT_EXCEEDS_ORDER_TOTAL``: Returned if a refund
          amount is <= $0.00 or exceeds the order total. Call
          ``lookup_order_and_customer`` to fetch the exact ``total_amount``.
        - ``ORDER_NOT_FOUND`` / ``SKU_NOT_FOUND``: Returned when ``target_id`` does not
          exist.
        - ``ORDER_ALREADY_REFUNDED``: Returned when attempting a duplicate refund.
        - ``INVALID_APPROVAL_TOKEN`` / ``APPROVAL_TOKEN_MISMATCH`` /
          ``APPROVAL_ALREADY_EXECUTED``: Returned when an invalid or reused HITL token
          is supplied.
        - ``DATABASE_ERROR``: Returned on SQLite errors.
    """
    try:
        validated = ExecuteRetailActionInput(
            action_type=action_type,  # type: ignore[arg-type]
            target_id=target_id,
            amount=amount,
            quantity=quantity,
            reason=reason,
            approval_token=approval_token,
            human_approved=human_approved,
        )
    except ValidationError as exc:
        return _error_response(
            "VALIDATION_ERROR",
            "Invalid execute_approved_retail_action arguments.",
            (
                "Verify action_type ('refund' or 'restock_po'), non-empty target_id, "
                f"non-negative amount (<= ${MAX_REFUND_AMOUNT_USD:.2f} for refunds), "
                f"and quantity in 1..{MAX_RESTOCK_UNITS}."
            ),
            details={"validation_errors": exc.errors()},
        )

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _open_connection(db_path)

        if validated.action_type == "refund":
            order_row = conn.execute(
                "SELECT order_id, status, total_amount, quantity, sku_id "
                "FROM orders WHERE UPPER(order_id) = UPPER(?)",
                (validated.target_id,),
            ).fetchone()
            if order_row is None:
                samples = _sample_ids(conn, "orders", "order_id", limit=5)
                return _error_response(
                    "ORDER_NOT_FOUND",
                    f"Order '{validated.target_id}' was not found.",
                    (
                        "Call lookup_order_and_customer to verify the order ID. "
                        f"Sample valid IDs: {', '.join(samples)}."
                    ),
                    details={"target_id": validated.target_id, "sample_order_ids": samples},
                )
            if str(order_row["status"]) == "refunded":
                return _error_response(
                    "ORDER_ALREADY_REFUNDED",
                    f"Order '{order_row['order_id']}' is already marked as refunded.",
                    "No further action is required; inform the user that the refund is complete.",
                    retryable=False,
                    details={"order_id": str(order_row["order_id"])},
                )
            if validated.amount <= 0.0:
                return _error_response(
                    "INVALID_AMOUNT",
                    "Refund amount must be strictly greater than $0.00.",
                    (
                        f"Pass amount={float(order_row['total_amount']):.2f} (or a valid "
                        "partial refund amount > 0) based on the order record."
                    ),
                    details={"order_total_amount": float(order_row["total_amount"])},
                )
            order_total = float(order_row["total_amount"])
            if validated.amount > order_total:
                return _error_response(
                    "AMOUNT_EXCEEDS_ORDER_TOTAL",
                    (
                        f"Requested refund ${validated.amount:.2f} exceeds order "
                        f"total ${order_total:.2f}."
                    ),
                    f"Retry with amount <= {order_total:.2f}.",
                    details={"requested_amount": validated.amount, "order_total": order_total},
                )
            canonical_target_id = str(order_row["order_id"])
            effective_amount = round(validated.amount, 2)
            effective_quantity = int(order_row["quantity"])
            action_summary = (
                f"Refund ${effective_amount:.2f} for order {canonical_target_id}"
            )
        else:
            sku_row = conn.execute(
                "SELECT sku_id, name, unit_cost, on_hand "
                "FROM skus WHERE UPPER(sku_id) = UPPER(?)",
                (validated.target_id,),
            ).fetchone()
            if sku_row is None:
                samples = _sample_ids(conn, "skus", "sku_id", limit=5)
                return _error_response(
                    "SKU_NOT_FOUND",
                    f"SKU '{validated.target_id}' was not found.",
                    (
                        "Call get_store_inventory_status to verify the SKU ID. "
                        f"Sample valid IDs: {', '.join(samples)}."
                    ),
                    details={"target_id": validated.target_id, "sample_sku_ids": samples},
                )
            canonical_target_id = str(sku_row["sku_id"])
            computed_cost = round(float(sku_row["unit_cost"]) * validated.quantity, 2)
            # Prevent under-reporting PO cost to bypass HITL threshold.
            effective_amount = (
                round(max(validated.amount, computed_cost), 2)
                if validated.amount > 0.0
                else computed_cost
            )
            effective_quantity = int(validated.quantity)
            action_summary = (
                f"Restock PO for {effective_quantity} units of {canonical_target_id} "
                f"({sku_row['name']}) totaling ${effective_amount:.2f}"
            )

        requires_hitl, hitl_reason = is_high_stakes_action(
            validated.action_type, effective_amount, effective_quantity
        )

        # Low-stakes action under policy thresholds -> execute immediately.
        if not requires_hitl:
            return _execute_db_write(
                conn,
                action_type=validated.action_type,
                target_id=canonical_target_id,
                amount_usd=effective_amount,
                quantity=effective_quantity,
                reason=validated.reason,
                requires_hitl=False,
            )

        # High-stakes action -> strict HITL verification.
        resolved_token = validated.approval_token
        tool_confirmation = (
            getattr(tool_context, "tool_confirmation", None)
            if tool_context is not None
            else None
        )

        # Case 1: ADK ToolConfirmation response arrived on resume.
        if tool_confirmation is not None:
            payload = getattr(tool_confirmation, "payload", None)
            if not resolved_token and isinstance(payload, dict):
                token_from_payload = payload.get("approval_token")
                if isinstance(token_from_payload, str) and token_from_payload.strip():
                    resolved_token = token_from_payload.strip()

            confirmed = bool(getattr(tool_confirmation, "confirmed", False))
            if not confirmed:
                now_iso = _utc_now_iso()
                if resolved_token:
                    conn.execute(
                        """
                        UPDATE pending_approvals
                        SET status = 'rejected', decided_at = ?, reviewer_note = ?
                        WHERE approval_token = ?
                        """,
                        (now_iso, "Rejected via ADK ToolConfirmation.", resolved_token),
                    )
                conn.execute(
                    """
                    INSERT INTO action_audit_log (
                        action_type, target_id, payload_json, approval_token, status, executed_at
                    ) VALUES (?, ?, ?, ?, 'rejected', ?)
                    """,
                    (
                        validated.action_type,
                        canonical_target_id,
                        json.dumps(
                            {
                                "action_type": validated.action_type,
                                "target_id": canonical_target_id,
                                "amount_usd": effective_amount,
                                "quantity": effective_quantity,
                                "reason": validated.reason,
                                "rejected_by": "human_reviewer",
                            },
                            sort_keys=True,
                        ),
                        resolved_token,
                        now_iso,
                    ),
                )
                conn.commit()
                return ExecuteRetailActionOutput(
                    status="rejected",
                    action_type=validated.action_type,
                    target_id=canonical_target_id,
                    amount_usd=effective_amount,
                    quantity=effective_quantity,
                    requires_hitl=True,
                    approval_token=resolved_token,
                    audit_log_id=None,
                    action_summary=action_summary,
                    message=(
                        f"High-stakes action was rejected by the human reviewer: {action_summary}."
                    ),
                    updated_state={"rejected": True},
                ).model_dump()

            # Explicitly confirmed via ADK ToolConfirmation -> execute!
            return _execute_db_write(
                conn,
                action_type=validated.action_type,
                target_id=canonical_target_id,
                amount_usd=effective_amount,
                quantity=effective_quantity,
                reason=validated.reason,
                requires_hitl=True,
                approval_token=resolved_token,
                reviewer_note="Approved via ADK ToolConfirmation.",
            )

        # Case 2: Check persisted approval_token in SQLite (with or without ToolContext).
        if resolved_token:
            approval_row = conn.execute(
                """
                SELECT approval_token, action_type, target_id, requested_amount,
                       requested_quantity, status, reviewer_note
                FROM pending_approvals
                WHERE approval_token = ?
                """,
                (resolved_token,),
            ).fetchone()
            if approval_row is None:
                return _error_response(
                    "INVALID_APPROVAL_TOKEN",
                    f"Approval token '{resolved_token}' was not found in pending_approvals.",
                    (
                        "Call execute_approved_retail_action without a fabricated token so "
                        "the system can issue a valid HITL approval request."
                    ),
                    details={"approval_token": resolved_token},
                )
            if (
                str(approval_row["action_type"]) != validated.action_type
                or str(approval_row["target_id"]).upper() != canonical_target_id.upper()
            ):
                return _error_response(
                    "APPROVAL_TOKEN_MISMATCH",
                    (
                        f"Approval token '{resolved_token}' is bound to "
                        f"{approval_row['action_type']} on {approval_row['target_id']}, "
                        f"not {validated.action_type} on {canonical_target_id}."
                    ),
                    "Supply the matching approval_token for this exact action and target.",
                    retryable=False,
                    details={"approval_token": resolved_token},
                )

            token_status = str(approval_row["status"])
            if token_status == "rejected":
                return ExecuteRetailActionOutput(
                    status="rejected",
                    action_type=validated.action_type,
                    target_id=canonical_target_id,
                    amount_usd=effective_amount,
                    quantity=effective_quantity,
                    requires_hitl=True,
                    approval_token=resolved_token,
                    audit_log_id=None,
                    action_summary=action_summary,
                    message=f"Action cannot execute because token '{resolved_token}' was rejected.",
                    updated_state={"rejected": True},
                ).model_dump()
            if token_status == "executed":
                return _error_response(
                    "APPROVAL_ALREADY_EXECUTED",
                    f"Approval token '{resolved_token}' has already been executed.",
                    "Do not replay an already-executed approval token.",
                    retryable=False,
                    details={"approval_token": resolved_token},
                )
            if token_status == "approved" or (
                token_status == "pending" and validated.human_approved is True
            ):
                return _execute_db_write(
                    conn,
                    action_type=validated.action_type,
                    target_id=canonical_target_id,
                    amount_usd=effective_amount,
                    quantity=effective_quantity,
                    reason=validated.reason,
                    requires_hitl=True,
                    approval_token=resolved_token,
                    reviewer_note=str(approval_row["reviewer_note"] or "Human approved."),
                )
            # Still pending and not yet approved -> remain paused.
            return ExecuteRetailActionOutput(
                status="pending_approval",
                action_type=validated.action_type,
                target_id=canonical_target_id,
                amount_usd=effective_amount,
                quantity=effective_quantity,
                requires_hitl=True,
                approval_token=resolved_token,
                audit_log_id=None,
                action_summary=action_summary,
                message=(
                    f"Human approval is still pending for token '{resolved_token}'. "
                    f"{hitl_reason or ''}"
                ).strip(),
                updated_state={"pending_approval": True},
            ).model_dump()

        # Case 3: No approval token yet -> persist pending approval and pause!
        new_token = _create_pending_approval(
            conn,
            action_type=validated.action_type,
            target_id=canonical_target_id,
            amount_usd=effective_amount,
            quantity=effective_quantity,
            reason=validated.reason or action_summary,
        )
        confirmation_payload = {
            "approval_token": new_token,
            "action_type": validated.action_type,
            "target_id": canonical_target_id,
            "amount_usd": effective_amount,
            "quantity": effective_quantity,
            "reason": validated.reason,
            "action_summary": action_summary,
            "hitl_reason": hitl_reason,
        }
        hint_text = (
            f"Approval required ({new_token}): {action_summary}. {hitl_reason or ''}"
        ).strip()

        if tool_context is not None and hasattr(tool_context, "request_confirmation"):
            tool_context.request_confirmation(
                hint=hint_text,
                payload=confirmation_payload,
            )

        return ExecuteRetailActionOutput(
            status="pending_approval",
            action_type=validated.action_type,
            target_id=canonical_target_id,
            amount_usd=effective_amount,
            quantity=effective_quantity,
            requires_hitl=True,
            approval_token=new_token,
            audit_log_id=None,
            action_summary=action_summary,
            message=(
                f"Execution paused for human-in-the-loop approval (token: {new_token}). "
                f"{hitl_reason or ''}"
            ).strip(),
            updated_state={"pending_approval": True},
        ).model_dump()
    except sqlite3.Error as exc:
        logger.error("SQLite error in execute_approved_retail_action: %s", exc)
        return _error_response(
            "DATABASE_ERROR",
            f"Retail write execution failed: {exc}",
            "Verify database connectivity and retry after inspecting pending_approvals.",
            retryable=True,
        )
    except Exception as exc:  # pragma: no cover - defensive safety net
        logger.exception("Unexpected error in execute_approved_retail_action")
        return _error_response(
            "INTERNAL_TOOL_ERROR",
            f"Unexpected tool failure: {exc}",
            "Inspect audit logs before retrying to avoid duplicate actions.",
            retryable=False,
        )
    finally:
        if conn is not None:
            conn.close()


# ---------------------------------------------------------------------------
# HITL Server/UI Endpoint Helpers (NOT registered as LLM tools)
# ---------------------------------------------------------------------------
def approve_pending_action(
    approval_token: str,
    reviewer_note: str = "",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Approve a pending HITL request and execute the underlying retail write.

    Intended for the HITL web/API endpoint (not exposed as an LLM tool).

    Args:
        approval_token: Persisted token from ``pending_approvals`` (``"HITL-..."``).
        reviewer_note: Optional reviewer comment recorded in the approval & audit log.
        db_path: Optional SQLite database path override.

    Returns:
        Dict[str, Any]: Executed ``ExecuteRetailActionOutput`` dict or
        ``ToolErrorResponse`` dict on error.
    """
    token = (approval_token or "").strip()
    if not token:
        return _error_response(
            "VALIDATION_ERROR",
            "approval_token must be a non-empty string.",
            "Provide the HITL approval_token returned when the action paused.",
        )

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _open_connection(db_path)
        row = conn.execute(
            """
            SELECT approval_token, action_type, target_id, requested_amount,
                   requested_quantity, reason, status
            FROM pending_approvals
            WHERE approval_token = ?
            """,
            (token,),
        ).fetchone()
        if row is None:
            return _error_response(
                "APPROVAL_TOKEN_NOT_FOUND",
                f"Pending approval token '{token}' was not found.",
                "List pending approvals to confirm the token before approving.",
                details={"approval_token": token},
            )

        current_status = str(row["status"])
        if current_status != "pending":
            return _error_response(
                "APPROVAL_ALREADY_DECIDED",
                f"Approval token '{token}' already has status '{current_status}'.",
                "Only tokens in 'pending' status can be approved.",
                retryable=False,
                details={"approval_token": token, "status": current_status},
            )

        now_iso = _utc_now_iso()
        conn.execute(
            """
            UPDATE pending_approvals
            SET status = 'approved', decided_at = ?, reviewer_note = ?
            WHERE approval_token = ?
            """,
            (now_iso, reviewer_note.strip(), token),
        )
        conn.commit()

        return _execute_db_write(
            conn,
            action_type=str(row["action_type"]),
            target_id=str(row["target_id"]),
            amount_usd=float(row["requested_amount"]),
            quantity=int(row["requested_quantity"]),
            reason=str(row["reason"]),
            requires_hitl=True,
            approval_token=token,
            reviewer_note=reviewer_note.strip() or "Approved by human operator.",
        )
    except sqlite3.Error as exc:
        logger.error("SQLite error in approve_pending_action: %s", exc)
        return _error_response(
            "DATABASE_ERROR",
            f"Approval execution failed: {exc}",
            "Verify database state and retry approval.",
            retryable=True,
        )
    finally:
        if conn is not None:
            conn.close()


def reject_pending_action(
    approval_token: str,
    reviewer_note: str = "",
    db_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Reject a pending HITL request without mutating orders or inventory.

    Intended for the HITL web/API endpoint (not exposed as an LLM tool).

    Args:
        approval_token: Persisted token from ``pending_approvals`` (``"HITL-..."``).
        reviewer_note: Optional explanation for rejecting the action.
        db_path: Optional SQLite database path override.

    Returns:
        Dict[str, Any]: Rejected ``ExecuteRetailActionOutput`` dict or
        ``ToolErrorResponse`` dict on error.
    """
    token = (approval_token or "").strip()
    if not token:
        return _error_response(
            "VALIDATION_ERROR",
            "approval_token must be a non-empty string.",
            "Provide the HITL approval_token returned when the action paused.",
        )

    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _open_connection(db_path)
        row = conn.execute(
            """
            SELECT approval_token, action_type, target_id, requested_amount,
                   requested_quantity, reason, status
            FROM pending_approvals
            WHERE approval_token = ?
            """,
            (token,),
        ).fetchone()
        if row is None:
            return _error_response(
                "APPROVAL_TOKEN_NOT_FOUND",
                f"Pending approval token '{token}' was not found.",
                "List pending approvals to confirm the token before rejecting.",
                details={"approval_token": token},
            )

        current_status = str(row["status"])
        if current_status != "pending":
            return _error_response(
                "APPROVAL_ALREADY_DECIDED",
                f"Approval token '{token}' already has status '{current_status}'.",
                "Only tokens in 'pending' status can be rejected.",
                retryable=False,
                details={"approval_token": token, "status": current_status},
            )

        now_iso = _utc_now_iso()
        note = reviewer_note.strip() or "Rejected by human operator."
        conn.execute(
            """
            UPDATE pending_approvals
            SET status = 'rejected', decided_at = ?, reviewer_note = ?
            WHERE approval_token = ?
            """,
            (now_iso, note, token),
        )
        audit_payload = {
            "action_type": str(row["action_type"]),
            "target_id": str(row["target_id"]),
            "amount_usd": float(row["requested_amount"]),
            "quantity": int(row["requested_quantity"]),
            "reason": str(row["reason"]),
            "reviewer_note": note,
        }
        cursor = conn.execute(
            """
            INSERT INTO action_audit_log (
                action_type, target_id, payload_json, approval_token, status, executed_at
            ) VALUES (?, ?, ?, ?, 'rejected', ?)
            """,
            (
                str(row["action_type"]),
                str(row["target_id"]),
                json.dumps(audit_payload, sort_keys=True),
                token,
                now_iso,
            ),
        )
        audit_log_id = int(cursor.lastrowid) if cursor.lastrowid is not None else None
        conn.commit()

        action_type = str(row["action_type"])
        target_id = str(row["target_id"])
        amount_usd = float(row["requested_amount"])
        quantity = int(row["requested_quantity"])
        action_summary = (
            f"Rejected {action_type} on {target_id} "
            f"(amount=${amount_usd:.2f}, qty={quantity})."
        )
        return ExecuteRetailActionOutput(
            status="rejected",
            action_type=action_type,  # type: ignore[arg-type]
            target_id=target_id,
            amount_usd=round(amount_usd, 2),
            quantity=quantity,
            requires_hitl=True,
            approval_token=token,
            audit_log_id=audit_log_id,
            action_summary=action_summary,
            message=f"{action_summary} Reviewer note: {note}",
            updated_state={"rejected": True, "reviewer_note": note},
        ).model_dump()
    except sqlite3.Error as exc:
        logger.error("SQLite error in reject_pending_action: %s", exc)
        return _error_response(
            "DATABASE_ERROR",
            f"Rejection update failed: {exc}",
            "Verify database state and retry rejection.",
            retryable=True,
        )
    finally:
        if conn is not None:
            conn.close()


def list_pending_approvals(
    status: Optional[str] = None,
    db_path: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return pending approval records from SQLite for UI/server inspection."""
    conn: Optional[sqlite3.Connection] = None
    try:
        conn = _open_connection(db_path)
        if status:
            rows = conn.execute(
                "SELECT * FROM pending_approvals WHERE status = ? ORDER BY created_at DESC",
                (status,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM pending_approvals ORDER BY created_at DESC"
            ).fetchall()
        return [dict(row) for row in rows]
    finally:
        if conn is not None:
            conn.close()
