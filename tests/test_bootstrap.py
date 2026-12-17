"""Unit tests for Wave 1 bootstrap: model routing, secret management, and DB seeding."""

from __future__ import annotations

import sqlite3
from pathlib import Path
from types import SimpleNamespace

import pytest

from northstar_agent.config.models import (
    FAST_MODEL,
    PLANNING_MODEL,
    TaskCategory,
    get_model_config,
    select_model_for_task,
)
from northstar_agent.config.secrets import (
    SecretManagerLoader,
    SecretNotFoundError,
    clear_secret_cache,
    describe_secret_source,
)
from northstar_agent.data.seed_db import seed_database


def test_strategic_model_routing() -> None:
    """Fast tasks route to Flash and planning/critic tasks route to Pro."""
    assert select_model_for_task(TaskCategory.INTENT_ROUTING) == FAST_MODEL
    assert select_model_for_task(TaskCategory.ORDER_INVENTORY_LOOKUP) == FAST_MODEL
    assert select_model_for_task(TaskCategory.ACTION_EXECUTION_UI) == FAST_MODEL
    assert select_model_for_task(TaskCategory.POLICY_AND_MARGIN_PLANNING) == PLANNING_MODEL
    assert select_model_for_task(TaskCategory.SELF_EVAL_CRITIC) == PLANNING_MODEL

    summary = get_model_config()
    assert summary["fast_model"] == FAST_MODEL
    assert summary["planning_model"] == PLANNING_MODEL
    assert "policy_and_margin_planning" in summary["routes"]


def test_secret_loader_uses_gcp_secret_manager_when_project_set() -> None:
    """When GCP_PROJECT_ID is set, SecretManagerLoader calls Secret Manager first."""
    captured_requests = []

    class FakeSecretManagerClient:
        def access_secret_version(self, *, request: dict) -> object:
            captured_requests.append(request)
            return SimpleNamespace(payload=SimpleNamespace(data=b"synthetic-test-token-value"))

    loader = SecretManagerLoader(
        project_id="demo-retail-project",
        client=FakeSecretManagerClient(),
    )
    value = loader.get_secret("GOOGLE_API_KEY")
    assert value == "synthetic-test-token-value"
    assert captured_requests == [
        {"name": "projects/demo-retail-project/secrets/GOOGLE_API_KEY/versions/latest"}
    ]
    assert loader.describe_source("GOOGLE_API_KEY")["backend"] == "gcp_secret_manager"


def test_secret_loader_local_env_fallback_and_placeholder_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Local fallback loads from env and rejects example placeholders."""
    clear_secret_cache()
    monkeypatch.delenv("GCP_PROJECT_ID", raising=False)
    monkeypatch.setenv("GOOGLE_API_KEY", "your-gemini-api-key-here")

    loader = SecretManagerLoader(project_id="")
    assert loader.get_secret("GOOGLE_API_KEY", required=False) is None
    with pytest.raises(SecretNotFoundError):
        loader.get_secret("GOOGLE_API_KEY", required=True)

    monkeypatch.setenv("GOOGLE_API_KEY", "local-synthetic-key-12345")
    assert loader.get_secret("GOOGLE_API_KEY", use_cache=False) == "local-synthetic-key-12345"
    meta = describe_secret_source("GOOGLE_API_KEY")
    assert meta["backend"] == "local_env"
    assert meta["env_var_configured"] is True


def test_seed_database_is_idempotent(tmp_path: Path) -> None:
    """Running seed_database multiple times preserves exact synthetic row counts."""
    db_file = tmp_path / "northstar.db"
    first = seed_database(db_file)
    second = seed_database(db_file)
    assert first == second == db_file

    conn = sqlite3.connect(str(db_file))
    try:
        sku_count = conn.execute("SELECT COUNT(*) FROM skus").fetchone()[0]
        order_count = conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
        }
    finally:
        conn.close()

    assert sku_count == 12
    assert order_count == 8
    assert {"skus", "orders", "pending_approvals", "action_audit_log", "memory_facts"}.issubset(
        tables
    )
