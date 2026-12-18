"""Persistent SQLite ADK session service and conversation history compaction.

Provides:
- ``create_session_service``: ADK ``DatabaseSessionService`` backed by local SQLite
  (``data/sessions.db`` or ``NORTHSTAR_SESSIONS_DB_PATH``) so multi-turn session
  state survives process restarts.
- ``build_events_compaction_config``: ADK ``EventsCompactionConfig`` factory to
  summarize older session events automatically.
- ``SlidingWindowCompactor``: Deterministic turn/character window compactor for
  bounded context windows independent of LLM summarization.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Union

from google.adk.apps.app import EventsCompactionConfig
from google.adk.apps.base_events_summarizer import BaseEventsSummarizer
from google.adk.sessions import DatabaseSessionService

from northstar_agent.observability.logging import get_logger

DEFAULT_SESSIONS_DB_PATH = Path("data/sessions.db")

logger = get_logger("northstar_agent.memory.session_service")


def get_sessions_db_path(db_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve the SQLite sessions DB path from argument or ``NORTHSTAR_SESSIONS_DB_PATH``."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.getenv("NORTHSTAR_SESSIONS_DB_PATH", "").strip()
    return Path(env_path) if env_path else DEFAULT_SESSIONS_DB_PATH


def create_session_service(
    db_path: Optional[Union[str, Path]] = None,
) -> DatabaseSessionService:
    """Create a persistent ADK ``DatabaseSessionService`` backed by local SQLite.

    Automatically creates parent directories for the database file if missing.

    Args:
        db_path: Optional path to the SQLite file. Defaults to
            ``NORTHSTAR_SESSIONS_DB_PATH`` or ``data/sessions.db``.

    Returns:
        Configured ``DatabaseSessionService`` instance.
    """
    resolved_path = get_sessions_db_path(db_path).resolve()
    resolved_path.parent.mkdir(parents=True, exist_ok=True)

    # ADK 2.x DatabaseSessionService uses SQLAlchemy create_async_engine().
    db_url = f"sqlite+aiosqlite:///{resolved_path}"
    service = DatabaseSessionService(db_url=db_url)
    logger.info(
        "session_service_initialized",
        db_path=str(resolved_path),
        backend="sqlite",
    )
    return service


def build_events_compaction_config(
    compaction_interval: int = 6,
    overlap_size: int = 2,
    *,
    summarizer: Optional[BaseEventsSummarizer] = None,
) -> EventsCompactionConfig:
    """Build an ADK ``EventsCompactionConfig`` for sliding-window event compaction.

    Args:
        compaction_interval: Number of new invocations between compaction runs.
        overlap_size: Number of preceding invocations retained as overlap context.
        summarizer: Optional custom ADK ``BaseEventsSummarizer`` override.

    Returns:
        Configured ADK ``EventsCompactionConfig`` instance.
    """
    if compaction_interval < 1:
        raise ValueError("compaction_interval must be >= 1.")
    if overlap_size < 0:
        raise ValueError("overlap_size must be >= 0.")

    kwargs: Dict[str, Any] = {
        "compaction_interval": compaction_interval,
        "overlap_size": overlap_size,
    }
    if summarizer is not None:
        kwargs["summarizer"] = summarizer
    return EventsCompactionConfig(**kwargs)


class SlidingWindowCompactor:
    """Deterministic history compactor bounding conversation turns and character budget.

    Preserves system/context messages while trimming older conversational turns
    and folding dropped turns into a compact deterministic summary message so
    prompt context stays strictly bounded even without an LLM summarizer.
    """

    SUMMARY_PREFIX = "[Compacted history summary]"

    def __init__(
        self,
        max_turns: int = 8,
        max_chars: int = 6000,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1.")
        if max_chars < 100:
            raise ValueError("max_chars must be >= 100.")
        self.max_turns = max_turns
        self.max_chars = max_chars

    @staticmethod
    def _message_text(message: Dict[str, Any]) -> str:
        content = message.get("content", "")
        return content if isinstance(content, str) else str(content)

    @classmethod
    def _build_summary_message(
        cls,
        dropped_messages: Sequence[Dict[str, Any]],
        max_summary_chars: int,
    ) -> Dict[str, Any]:
        snippets: List[str] = []
        for msg in dropped_messages:
            role = str(msg.get("role", "unknown")).strip()
            text = " ".join(cls._message_text(msg).split())
            if len(text) > 80:
                text = f"{text[:77]}..."
            snippets.append(f"{role}: {text}")

        header = f"{cls.SUMMARY_PREFIX} ({len(dropped_messages)} earlier turns): "
        body = " | ".join(snippets)
        combined = f"{header}{body}"
        if len(combined) > max_summary_chars:
            cutoff = max(len(header), max_summary_chars - 3)
            combined = f"{combined[:cutoff]}..."

        return {"role": "system", "content": combined}

    def compact_history(
        self,
        messages: Sequence[Dict[str, Any]],
        max_turns: Optional[int] = None,
        max_chars: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Compact a sequence of role/content message dicts within turn and char limits.

        Args:
            messages: Ordered list of message dictionaries (e.g. ``{"role": ..., "content": ...}``).
            max_turns: Optional override for maximum retained non-system turns.
            max_chars: Optional override for maximum total character budget.

        Returns:
            A new list of compacted message dictionaries.
        """
        if not messages:
            return []

        turn_limit = self.max_turns if max_turns is None else max_turns
        char_limit = self.max_chars if max_chars is None else max_chars
        if turn_limit < 1:
            raise ValueError("max_turns must be >= 1.")
        if char_limit < 100:
            raise ValueError("max_chars must be >= 100.")

        system_messages: List[Dict[str, Any]] = []
        conversational: List[Dict[str, Any]] = []
        for msg in messages:
            copied = dict(msg)
            role = str(copied.get("role", "")).lower()
            if role == "system":
                system_messages.append(copied)
            else:
                conversational.append(copied)

        dropped: List[Dict[str, Any]] = []
        kept = list(conversational)

        if len(kept) > turn_limit:
            overflow = len(kept) - turn_limit
            dropped.extend(kept[:overflow])
            kept = kept[overflow:]

        def _total_chars(
            sys_msgs: Sequence[Dict[str, Any]],
            summary_msg: Optional[Dict[str, Any]],
            recent_msgs: Sequence[Dict[str, Any]],
        ) -> int:
            total = sum(len(self._message_text(m)) for m in sys_msgs)
            if summary_msg is not None:
                total += len(self._message_text(summary_msg))
            total += sum(len(self._message_text(m)) for m in recent_msgs)
            return total

        summary_budget = max(80, min(600, char_limit // 4))
        summary_msg = (
            self._build_summary_message(dropped, summary_budget) if dropped else None
        )

        # Trim oldest kept conversational turns until total character count fits char_limit.
        while len(kept) > 1 and _total_chars(system_messages, summary_msg, kept) > char_limit:
            dropped.append(kept.pop(0))
            summary_msg = self._build_summary_message(dropped, summary_budget)

        # If a single remaining turn still exceeds the remaining character budget, truncate it.
        if kept and _total_chars(system_messages, summary_msg, kept) > char_limit:
            fixed_chars = _total_chars(system_messages, summary_msg, [])
            remaining = max(32, char_limit - fixed_chars)
            last_text = self._message_text(kept[-1])
            if len(last_text) > remaining:
                kept[-1] = {
                    **kept[-1],
                    "content": f"{last_text[: max(1, remaining - 3)]}...",
                }

        compacted: List[Dict[str, Any]] = list(system_messages)
        if summary_msg is not None:
            compacted.append(summary_msg)
        compacted.extend(kept)
        return compacted
