"""Strategic model routing configuration for Northstar Retail Ops Agent.

Routes latency-sensitive triage, read-only lookups, and UI emission to the fast
Flash tier, while routing multi-step policy/margin reasoning and self-evaluation
critiques to the deeper Pro tier.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from enum import Enum
from typing import Dict

FAST_MODEL: str = os.getenv("NORTHSTAR_FAST_MODEL", "gemini-3-flash-preview")
PLANNING_MODEL: str = os.getenv("NORTHSTAR_PLANNING_MODEL", "gemini-3.1-pro-preview")


class ModelTier(str, Enum):
    """Logical model cost/latency tier."""

    FAST = "fast"
    PLANNING = "planning"


class TaskCategory(str, Enum):
    """Agent task categories mapped to strategic model tiers."""

    INTENT_ROUTING = "intent_routing"
    ORDER_INVENTORY_LOOKUP = "order_inventory_lookup"
    ACTION_EXECUTION_UI = "action_execution_ui"
    POLICY_AND_MARGIN_PLANNING = "policy_and_margin_planning"
    SELF_EVAL_CRITIC = "self_eval_critic"
    MEMORY_SUMMARIZATION = "memory_summarization"


@dataclass(frozen=True)
class ModelRoute:
    """Routing decision metadata for a task category."""

    tier: ModelTier
    default_model: str
    rationale: str


MODEL_ROUTING_POLICY: Dict[TaskCategory, ModelRoute] = {
    TaskCategory.INTENT_ROUTING: ModelRoute(
        tier=ModelTier.FAST,
        default_model=FAST_MODEL,
        rationale="Low-latency intent classification and sub-agent delegation.",
    ),
    TaskCategory.ORDER_INVENTORY_LOOKUP: ModelRoute(
        tier=ModelTier.FAST,
        default_model=FAST_MODEL,
        rationale="Fast structured SQLite lookups with minimal reasoning overhead.",
    ),
    TaskCategory.ACTION_EXECUTION_UI: ModelRoute(
        tier=ModelTier.FAST,
        default_model=FAST_MODEL,
        rationale="Deterministic HITL confirmation gating and A2UI surface emission.",
    ),
    TaskCategory.POLICY_AND_MARGIN_PLANNING: ModelRoute(
        tier=ModelTier.PLANNING,
        default_model=PLANNING_MODEL,
        rationale="Multi-constraint refund eligibility, margin impact, and restock PO planning.",
    ),
    TaskCategory.SELF_EVAL_CRITIC: ModelRoute(
        tier=ModelTier.PLANNING,
        default_model=PLANNING_MODEL,
        rationale="High-accuracy policy compliance verification before responding to ops users.",
    ),
    TaskCategory.MEMORY_SUMMARIZATION: ModelRoute(
        tier=ModelTier.FAST,
        default_model=FAST_MODEL,
        rationale="Background asynchronous consolidation of PII-scrubbed session facts.",
    ),
}


def select_model_for_task(task: TaskCategory) -> str:
    """Return the configured Gemini model identifier for the given task category.

    Args:
        task: The logical agent task category being executed.

    Returns:
        Gemini model identifier string (e.g. ``gemini-3-flash-preview`` or
        ``gemini-3.1-pro-preview``).
    """
    route = MODEL_ROUTING_POLICY[task]
    if route.tier == ModelTier.PLANNING:
        return os.getenv("NORTHSTAR_PLANNING_MODEL", PLANNING_MODEL)
    return os.getenv("NORTHSTAR_FAST_MODEL", FAST_MODEL)


def get_model_config() -> Dict[str, object]:
    """Return a JSON-serializable summary of active model routing configuration."""
    return {
        "fast_model": select_model_for_task(TaskCategory.INTENT_ROUTING),
        "planning_model": select_model_for_task(TaskCategory.POLICY_AND_MARGIN_PLANNING),
        "routes": {
            category.value: {
                "tier": route.tier.value,
                "model": select_model_for_task(category),
                "rationale": route.rationale,
            }
            for category, route in MODEL_ROUTING_POLICY.items()
        },
    }
