"""Strict Pydantic v2 input/output schemas and policy constants for Northstar Retail tools."""

from __future__ import annotations

from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# ---------------------------------------------------------------------------
# Policy & guardrail thresholds (Northstar Retail Operations Policy)
# ---------------------------------------------------------------------------
REFUND_HITL_THRESHOLD_USD: float = 100.0
RESTOCK_BULK_UNITS_THRESHOLD: int = 50
RESTOCK_BULK_COST_THRESHOLD_USD: float = 1000.0
MAX_REFUND_AMOUNT_USD: float = 2500.0
MAX_RESTOCK_UNITS: int = 500
MIN_GROSS_MARGIN_PCT: float = 20.0


class ToolErrorResponse(BaseModel):
    """Structured error payload returned by all tools instead of raising raw exceptions."""

    status: Literal["error"] = "error"
    error_code: str = Field(..., description="Machine-readable error identifier.")
    message: str = Field(..., description="Human-readable description of what failed.")
    recovery_instructions: str = Field(
        ...,
        description="Actionable guidance telling the agent how to recover or retry.",
    )
    retryable: bool = Field(
        default=True,
        description="Whether retrying with corrected arguments is likely to succeed.",
    )
    details: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional structured metadata to aid recovery.",
    )


# ---------------------------------------------------------------------------
# Tool 1: lookup_order_and_customer
# ---------------------------------------------------------------------------
class LookupOrderInput(BaseModel):
    """Strict input schema for ``lookup_order_and_customer``."""

    model_config = ConfigDict(extra="forbid")

    order_id: Optional[str] = Field(
        default=None,
        description="Exact Northstar order ID (e.g., 'NS-ORD-5001').",
    )
    customer_email: Optional[str] = Field(
        default=None,
        description="Customer email address to search (case-insensitive).",
    )
    customer_id: Optional[str] = Field(
        default=None,
        description="Exact Northstar customer ID (e.g., 'NS-CUST-901').",
    )

    @field_validator("order_id", "customer_email", "customer_id", mode="before")
    @classmethod
    def _strip_optional_strings(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Lookup keys must be strings.")
        cleaned = value.strip()
        return cleaned or None

    @model_validator(mode="after")
    def _require_at_least_one_key(self) -> LookupOrderInput:
        if not any([self.order_id, self.customer_email, self.customer_id]):
            raise ValueError(
                "At least one of 'order_id', 'customer_email', or 'customer_id' must be provided."
            )
        return self


class OrderCustomerRecord(BaseModel):
    """Single order joined with customer and SKU summary metadata."""

    order_id: str
    customer_id: str
    customer_name: str
    customer_email: str
    customer_phone: str
    shipping_address: str
    payment_card_ref: str
    store_id: str
    sku_id: str
    sku_name: Optional[str] = None
    quantity: int
    total_amount: float
    status: str
    order_date: str
    return_window_days: int
    notes: str


class LookupOrderOutput(BaseModel):
    """Structured success output for ``lookup_order_and_customer``."""

    status: Literal["ok"] = "ok"
    match_count: int
    orders: List[OrderCustomerRecord]


# ---------------------------------------------------------------------------
# Tool 2: get_store_inventory_status
# ---------------------------------------------------------------------------
class InventoryStatusInput(BaseModel):
    """Strict input schema for ``get_store_inventory_status``."""

    model_config = ConfigDict(extra="forbid")

    sku_id: Optional[str] = Field(
        default=None,
        description="Optional Northstar SKU ID (e.g., 'NS-SKU-1001').",
    )
    store_id: Optional[str] = Field(
        default=None,
        description="Optional store identifier (e.g., 'STORE-SEA-01').",
    )
    only_low_stock: bool = Field(
        default=False,
        description="When True, returns only SKUs at or below their reorder point.",
    )

    @field_validator("sku_id", "store_id", mode="before")
    @classmethod
    def _strip_optional_filters(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Filter parameters must be strings.")
        cleaned = value.strip()
        return cleaned or None


class SkuInventoryRecord(BaseModel):
    """Computed inventory, margin, and replenishment metrics for one SKU."""

    sku_id: str
    name: str
    category: str
    store_id: str
    unit_cost: float
    retail_price: float
    gross_margin_usd: float
    gross_margin_pct: float
    on_hand: int
    reorder_point: int
    stock_status: Literal["critical", "low", "healthy"]
    recommended_reorder_qty: int
    supplier_name: str
    lead_time_days: int
    updated_at: str


class InventoryStatusOutput(BaseModel):
    """Structured success output for ``get_store_inventory_status``."""

    status: Literal["ok"] = "ok"
    total_skus: int
    low_stock_count: int
    critical_stock_count: int
    items: List[SkuInventoryRecord]


# ---------------------------------------------------------------------------
# Tool 3: draft_retail_action_plan
# ---------------------------------------------------------------------------
class DraftActionPlanInput(BaseModel):
    """Strict input schema for ``draft_retail_action_plan``."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["refund", "restock_po"] = Field(
        ...,
        description="Retail action type to evaluate: 'refund' or 'restock_po'.",
    )
    order_id: Optional[str] = Field(
        default=None,
        description="Target order ID when action_type is 'refund' (e.g., 'NS-ORD-5001').",
    )
    sku_id: Optional[str] = Field(
        default=None,
        description="Target SKU ID when action_type is 'restock_po' (e.g., 'NS-SKU-1001').",
    )
    quantity: int = Field(
        default=1,
        ge=1,
        le=MAX_RESTOCK_UNITS,
        description="Units to refund or restock (1 to MAX_RESTOCK_UNITS).",
    )
    reason: str = Field(
        default="",
        max_length=500,
        description="Operational reason for the refund or restock PO.",
    )
    store_id: Optional[str] = Field(
        default=None,
        description="Optional store identifier for cross-checking SKU/order ownership.",
    )

    @field_validator("order_id", "sku_id", "store_id", mode="before")
    @classmethod
    def _strip_optional_ids(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("Identifier fields must be strings.")
        cleaned = value.strip()
        return cleaned or None

    @field_validator("reason", mode="before")
    @classmethod
    def _strip_reason(cls, value: Optional[str]) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("Reason must be a string.")
        return value.strip()

    @model_validator(mode="after")
    def _validate_target_by_action_type(self) -> DraftActionPlanInput:
        if self.action_type == "refund" and not self.order_id:
            raise ValueError("action_type='refund' requires a non-empty 'order_id'.")
        if self.action_type == "restock_po" and not self.sku_id:
            raise ValueError("action_type='restock_po' requires a non-empty 'sku_id'.")
        return self


class RetailActionPlan(BaseModel):
    """Policy-evaluated plan produced before executing any retail write action."""

    action_type: Literal["refund", "restock_po"]
    target_id: str
    store_id: str
    sku_id: str
    sku_name: str
    quantity: int
    estimated_amount_usd: float
    unit_cost_usd: float
    retail_price_usd: float
    gross_margin_pct: float
    margin_impact_usd: float
    policy_eligible: bool
    policy_checks: List[str]
    policy_warnings: List[str]
    requires_hitl: bool
    hitl_reason: Optional[str] = None
    recommended_next_step: str
    reason: str


class DraftActionPlanOutput(BaseModel):
    """Structured success output for ``draft_retail_action_plan``."""

    status: Literal["ok"] = "ok"
    plan: RetailActionPlan
    requires_hitl: bool
    hitl_reason: Optional[str] = None
    policy_checks: List[str]
    policy_warnings: List[str]


# ---------------------------------------------------------------------------
# Tool 4: execute_approved_retail_action
# ---------------------------------------------------------------------------
class ExecuteRetailActionInput(BaseModel):
    """Strict input schema for ``execute_approved_retail_action``."""

    model_config = ConfigDict(extra="forbid")

    action_type: Literal["refund", "restock_po"] = Field(
        ...,
        description="Write action type: 'refund' or 'restock_po'.",
    )
    target_id: str = Field(
        ...,
        min_length=1,
        description="Target order_id (for 'refund') or sku_id (for 'restock_po').",
    )
    amount: float = Field(
        default=0.0,
        ge=0.0,
        description="Refund amount in USD or restock PO cost in USD.",
    )
    quantity: int = Field(
        default=1,
        ge=1,
        le=MAX_RESTOCK_UNITS,
        description="Number of units for restock_po (or refunded item count).",
    )
    reason: str = Field(
        default="",
        max_length=500,
        description="Business justification recorded in the audit log.",
    )
    approval_token: Optional[str] = Field(
        default=None,
        description="HITL approval token issued when a high-stakes action paused.",
    )
    human_approved: bool = Field(
        default=False,
        description="Indicates explicit human sign-off paired with a valid approval_token.",
    )

    @field_validator("target_id", mode="before")
    @classmethod
    def _strip_target_id(cls, value: Any) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError("'target_id' must be a non-empty string.")
        return value.strip()

    @field_validator("approval_token", mode="before")
    @classmethod
    def _strip_token(cls, value: Optional[str]) -> Optional[str]:
        if value is None:
            return None
        if not isinstance(value, str):
            raise ValueError("'approval_token' must be a string.")
        cleaned = value.strip()
        return cleaned or None

    @field_validator("reason", mode="before")
    @classmethod
    def _strip_exec_reason(cls, value: Optional[str]) -> str:
        if value is None:
            return ""
        if not isinstance(value, str):
            raise ValueError("'reason' must be a string.")
        return value.strip()

    @model_validator(mode="after")
    def _enforce_hard_caps(self) -> ExecuteRetailActionInput:
        if self.action_type == "refund" and self.amount > MAX_REFUND_AMOUNT_USD:
            raise ValueError(
                f"Refund amount ${self.amount:.2f} exceeds hard cap "
                f"of ${MAX_REFUND_AMOUNT_USD:.2f}."
            )
        return self


class ExecuteRetailActionOutput(BaseModel):
    """Structured output for ``execute_approved_retail_action`` and HITL helpers."""

    status: Literal["executed", "pending_approval", "rejected"]
    action_type: Literal["refund", "restock_po"]
    target_id: str
    amount_usd: float
    quantity: int
    requires_hitl: bool
    approval_token: Optional[str] = None
    audit_log_id: Optional[int] = None
    action_summary: str
    message: str
    updated_state: Dict[str, Any] = Field(default_factory=dict)
