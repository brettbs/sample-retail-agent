"""Deterministic unit tests for persistent ADK sessions, compaction, and async memory."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest
from google.adk.apps.app import EventsCompactionConfig

from northstar_agent.memory.async_memory import AsyncMemoryConsolidator
from northstar_agent.memory.session_service import (
    SlidingWindowCompactor,
    build_events_compaction_config,
    create_session_service,
)
from northstar_agent.observability.pii import (
    ADDRESS_REDACTED,
    CARD_REDACTED,
    EMAIL_REDACTED,
    PHONE_REDACTED,
    CloudDlpRedactor,
)


@pytest.mark.asyncio
async def test_database_session_service_persists_across_reinstantiation(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "nested_sessions" / "sessions.db"
    assert not db_file.exists()

    service_one = create_session_service(db_path=db_file)
    assert db_file.parent.exists()

    created = await service_one.create_session(
        app_name="northstar_retail_ops",
        user_id="ops-user-1",
        session_id="sess-persist-1",
        state={
            "active_order_id": "NS-ORD-5001",
            "pending_approval_token": "APPR-1001",
        },
    )
    assert db_file.exists()
    assert created.id == "sess-persist-1"
    assert created.state["active_order_id"] == "NS-ORD-5001"

    # Re-instantiate a completely fresh service pointing at the same SQLite file.
    service_two = create_session_service(db_path=db_file)
    reloaded = await service_two.get_session(
        app_name="northstar_retail_ops",
        user_id="ops-user-1",
        session_id="sess-persist-1",
    )
    assert reloaded is not None
    assert reloaded.id == "sess-persist-1"
    assert reloaded.state["active_order_id"] == "NS-ORD-5001"
    assert reloaded.state["pending_approval_token"] == "APPR-1001"


@pytest.mark.asyncio
async def test_create_session_service_respects_env_var(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    env_db = tmp_path / "env_dir" / "custom_sessions.db"
    monkeypatch.setenv("NORTHSTAR_SESSIONS_DB_PATH", str(env_db))

    service = create_session_service()
    assert env_db.parent.exists()
    session = await service.create_session(
        app_name="northstar_retail_ops",
        user_id="ops-user-2",
        session_id="sess-env-1",
        state={"store_id": "STORE-SEA-01"},
    )
    assert env_db.exists()
    assert session.state["store_id"] == "STORE-SEA-01"


def test_build_events_compaction_config_defaults_and_validation() -> None:
    default_cfg = build_events_compaction_config()
    assert isinstance(default_cfg, EventsCompactionConfig)
    assert default_cfg.compaction_interval == 6
    assert default_cfg.overlap_size == 2

    custom_cfg = build_events_compaction_config(compaction_interval=4, overlap_size=1)
    assert custom_cfg.compaction_interval == 4
    assert custom_cfg.overlap_size == 1

    with pytest.raises(ValueError):
        build_events_compaction_config(compaction_interval=0, overlap_size=1)
    with pytest.raises(ValueError):
        build_events_compaction_config(compaction_interval=4, overlap_size=-1)


def test_sliding_window_compactor_enforces_turn_and_char_limits() -> None:
    compactor = SlidingWindowCompactor(max_turns=4, max_chars=500)
    assert compactor.compact_history([]) == []

    messages: List[Dict[str, Any]] = [
        {"role": "system", "content": "You are Northstar Retail Ops Assistant."}
    ]
    for idx in range(10):
        role = "user" if idx % 2 == 0 else "assistant"
        messages.append(
            {
                "role": role,
                "content": (
                    f"Turn {idx}: reviewing SKU NS-SKU-1001 inventory "
                    "and order NS-ORD-5001."
                ),
            }
        )

    compacted = compactor.compact_history(messages, max_turns=4, max_chars=500)

    # Preserves original system prompt + adds deterministic summary + recent turns
    assert compacted[0]["role"] == "system"
    assert "Northstar Retail Ops Assistant" in compacted[0]["content"]
    assert compacted[1]["role"] == "system"
    assert compacted[1]["content"].startswith(SlidingWindowCompactor.SUMMARY_PREFIX)

    non_system = [m for m in compacted if m["role"] != "system"]
    assert 1 <= len(non_system) <= 4
    assert non_system[-1]["content"].startswith("Turn 9:")

    total_chars = sum(len(m["content"]) for m in compacted)
    assert total_chars <= 500


def test_sliding_window_compactor_truncates_oversized_single_turn() -> None:
    compactor = SlidingWindowCompactor(max_turns=8, max_chars=200)
    messages = [
        {"role": "system", "content": "Ops rules."},
        {"role": "user", "content": "X" * 1000},
    ]
    compacted = compactor.compact_history(messages)
    total_chars = sum(len(m["content"]) for m in compacted)
    assert total_chars <= 200
    assert compacted[-1]["content"].endswith("...")


@pytest.mark.asyncio
async def test_async_memory_consolidator_non_blocking_and_pii_scrubbed(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "northstar_memory_test.db"
    consolidator = AsyncMemoryConsolidator(db_path=db_file)

    raw_transcript = (
        "Operator checked order NS-ORD-5001 for SKU NS-SKU-1001 at STORE-SEA-01. "
        "Customer Maya Lin emailed maya.lin@example.com, phone 206-555-0142, "
        "address 742 Evergreen Way, Seattle, WA 98101, card 4111-1111-1111-4242. "
        "Refund >$100 queued for HITL approval."
    )

    task = consolidator.schedule_consolidation(
        session_id="sess-async-1",
        user_id="ops-lead-1",
        transcript_text=raw_transcript,
        fact_type="turn_summary",
    )

    assert isinstance(task, asyncio.Task)
    # Non-blocking: task has not yet executed before yielding to the event loop.
    assert not task.done()
    assert consolidator.pending_count == 1

    results = await consolidator.await_pending()
    assert len(results) == 1
    assert consolidator.pending_count == 0
    assert db_file.exists()

    facts = consolidator.fetch_recent_facts(session_id="sess-async-1", limit=5)
    assert len(facts) == 1
    fact = facts[0]

    assert fact["session_id"] == "sess-async-1"
    assert fact["user_id"] == "ops-lead-1"
    assert fact["fact_type"] == "turn_summary"

    content = fact["content_redacted"]
    assert "NS-ORD-5001" in content
    assert "NS-SKU-1001" in content
    assert "STORE-SEA-01" in content

    assert "maya.lin@example.com" not in content
    assert "206-555-0142" not in content
    assert "742 Evergreen Way" not in content
    assert "4111-1111-1111-4242" not in content

    assert EMAIL_REDACTED in content
    assert PHONE_REDACTED in content
    assert ADDRESS_REDACTED in content
    assert CARD_REDACTED in content


@pytest.mark.asyncio
async def test_async_memory_consolidator_filtering_ordering_and_custom_redactor(
    tmp_path: Path,
) -> None:
    db_file = tmp_path / "northstar_filter_test.db"

    class FakeDlpClient:
        def deidentify_content(self, request: Dict[str, Any]) -> Any:
            scrubbed = request["item"]["value"].replace(
                "devon.brooks@example.com", "[DLP_EMAIL]"
            )
            return SimpleNamespace(item=SimpleNamespace(value=scrubbed))

    custom_redactor = CloudDlpRedactor(
        project_id="northstar-demo-project",
        inspect_template="projects/northstar-demo-project/inspectTemplates/pii-v1",
        dlp_client=FakeDlpClient(),
    )
    consolidator = AsyncMemoryConsolidator(db_path=db_file, redactor=custom_redactor)

    consolidator.schedule_consolidation(
        session_id="sess-A",
        user_id="user-1",
        transcript_text="First check NS-ORD-5002 for devon.brooks@example.com",
        fact_type="lookup_fact",
    )
    await consolidator.await_pending()

    consolidator.schedule_consolidation(
        session_id="sess-A",
        user_id="user-1",
        transcript_text="Second check NS-ORD-5003 approved",
        fact_type="decision_fact",
    )
    consolidator.schedule_consolidation(
        session_id="sess-B",
        user_id="user-2",
        transcript_text="Restock planned for NS-SKU-1008 at STORE-DEN-02",
        fact_type="restock_fact",
    )
    await consolidator.await_pending()

    sess_a_facts = consolidator.fetch_recent_facts(session_id="sess-A", limit=10)
    assert len(sess_a_facts) == 2
    # Newest first
    assert sess_a_facts[0]["fact_type"] == "decision_fact"
    assert sess_a_facts[1]["fact_type"] == "lookup_fact"
    assert "[DLP_EMAIL]" in sess_a_facts[1]["content_redacted"]
    assert "devon.brooks@example.com" not in sess_a_facts[1]["content_redacted"]

    user_2_facts = consolidator.fetch_recent_facts(user_id="user-2", limit=10)
    assert len(user_2_facts) == 1
    assert user_2_facts[0]["session_id"] == "sess-B"
    assert "NS-SKU-1008" in user_2_facts[0]["content_redacted"]
