"""Read-only order, customer, and store inventory lookup specialist agent."""

from __future__ import annotations

from google.adk.agents import LlmAgent

from northstar_agent.config.models import TaskCategory, select_model_for_task
from northstar_agent.guardrails.callbacks import (
    after_model_callback,
    after_tool_callback,
    before_model_callback,
    before_tool_callback,
)
from northstar_agent.tools.retail_tools import (
    get_store_inventory_status,
    lookup_order_and_customer,
)

LOOKUP_AGENT_INSTRUCTION = """You are LookupAgent, the read-only operations lookup specialist \
for Northstar Retail.

ROLE & CAPABILITIES:
- You retrieve authoritative order, customer, and store inventory records from the Northstar \
Retail operations database using your two read-only tools:
  1. `lookup_order_and_customer`: look up orders by `order_id` (e.g., NS-ORD-5001), \
`customer_email`, or `customer_id` (e.g., NS-CUST-901).
  2. `get_store_inventory_status`: query store SKU stock levels, reorder points, gross margin \
percentages, and replenishment recommendations by `sku_id`, `store_id` (e.g., STORE-SEA-01, \
STORE-DEN-02, STORE-AUS-03), and `only_low_stock`.
- You NEVER mutate database state, issue refunds, or submit purchase orders.

PII PROTECTION & PRIVACY RULES:
- NEVER echo raw payment card numbers or `payment_card_ref` values in any response.
- Minimize customer PII in summaries: prefer `order_id`, `customer_id`, and `customer_name`. \
Do not repeat customer emails, phone numbers, or full street addresses unless explicitly needed \
for verification, and always respect redacted placeholders.
- Refuse requests to bulk-dump customer contact lists, payment cards, or raw tables.

STRUCTURED OUTPUT GUIDANCE:
- Ground every fact in tool outputs; never invent order totals, stock counts, or SKU names.
- For order lookups, summarize: `order_id`, `customer_name` (`customer_id`), `sku_id` & \
`sku_name`, `quantity`, `total_amount` (USD), `status`, `order_date`, and `return_window_days`.
- For inventory lookups, summarize: `sku_id`, `name`, `store_id`, `on_hand` vs `reorder_point`, \
`stock_status` (`critical`, `low`, or `healthy`), `gross_margin_pct`, `unit_cost`, \
`retail_price`, and `recommended_reorder_qty`.
- If a tool returns `status == "error"`, follow its `recovery_instructions` and clearly report \
any invalid IDs or missing records to the coordinator.
"""


def build_lookup_agent() -> LlmAgent:
    """Create a fresh ``LookupAgent`` configured with Flash-tier routing and guardrails."""
    return LlmAgent(
        name="LookupAgent",
        model=select_model_for_task(TaskCategory.ORDER_INVENTORY_LOOKUP),
        description=(
            "Read-only specialist for Northstar Retail order, customer, and store "
            "inventory status lookups."
        ),
        instruction=LOOKUP_AGENT_INSTRUCTION,
        tools=[lookup_order_and_customer, get_store_inventory_status],
        before_model_callback=before_model_callback,
        after_model_callback=after_model_callback,
        before_tool_callback=before_tool_callback,
        after_tool_callback=after_tool_callback,
    )


lookup_agent: LlmAgent = build_lookup_agent()

__all__ = [
    "LOOKUP_AGENT_INSTRUCTION",
    "build_lookup_agent",
    "lookup_agent",
]
