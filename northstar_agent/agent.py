"""ADK root_agent discovery shim for Northstar Retail Ops Agent.

Exposes module-level ``root_agent`` and ``app`` for Google ADK CLI,
``AgentEvaluator``, and Vertex AI Agent Engine deployment discovery.
"""

from __future__ import annotations

from northstar_agent.agents.coordinator import (
    DEFAULT_APP_NAME,
    app,
    build_root_coordinator,
    create_adk_app,
    create_runner,
    root_agent,
    run_agent_turn,
)

__all__ = [
    "DEFAULT_APP_NAME",
    "app",
    "build_root_coordinator",
    "create_adk_app",
    "create_runner",
    "root_agent",
    "run_agent_turn",
]
