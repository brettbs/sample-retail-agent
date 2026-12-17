"""Non-blocking asynchronous memory consolidation with PII scrubbing.

Schedules background ``asyncio.Task`` writes to the ``memory_facts`` SQLite
table so turn summaries and operational facts are persisted without blocking
user-facing agent responses. All text is scrubbed via ``redact_text`` prior to
persistence.
"""

from __future__ import annotations

import asyncio
import re
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Union

import aiosqlite

from northstar_agent.data.seed_db import get_db_path, seed_database
from northstar_agent.observability.logging import get_logger
from northstar_agent.observability.pii import redact_text

logger = get_logger("northstar_agent.memory.async_memory")

_OPS_ID_RE = re.compile(
    r"\b(?:NS-ORD-\d+|NS-SKU-\d+|NS-CUST-\d+|STORE-[A-Z]+-\d+|APPR-[A-Za-z0-9-]+)\b"
)


class AsyncMemoryConsolidator:
    """Extracts, PII-scrubs, and persists operational facts asynchronously."""

    def __init__(
        self,
        db_path: Optional[Union[str, Path]] = None,
        *,
        redactor: Optional[Any] = None,
        max_fact_chars: int = 500,
    ) -> None:
        self._db_path = get_db_path(db_path)
        self._redactor = redactor
        self._max_fact_chars = max(80, int(max_fact_chars))
        self._pending_tasks: Set[asyncio.Task] = set()
        self._db_initialized = False

    @property
    def db_path(self) -> Path:
        """Return the SQLite database path used for ``memory_facts`` storage."""
        return self._db_path

    @property
    def pending_count(self) -> int:
        """Return the number of currently in-flight consolidation tasks."""
        return len(self._pending_tasks)

    def _ensure_database_ready(self) -> None:
        if self._db_initialized and self._db_path.exists():
            return

        if not self._db_path.exists():
            seed_database(self._db_path)
            self._db_initialized = True
            return

        conn = sqlite3.connect(str(self._db_path))
        try:
            row = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='memory_facts'"
            ).fetchone()
        finally:
            conn.close()

        if row is None:
            seed_database(self._db_path)
        self._db_initialized = True

    def _scrub_text(self, text: str) -> str:
        if self._redactor is not None and hasattr(self._redactor, "redact_text"):
            return str(self._redactor.redact_text(text))
        return redact_text(text)

    def _extract_concise_fact(self, transcript_text: str) -> str:
        """Condense raw transcript text into a bounded, PII-scrubbed operational fact."""
        scrubbed = self._scrub_text(transcript_text or "")
        collapsed = " ".join(scrubbed.split())
        if not collapsed:
            return "Empty turn recorded."

        ops_ids = sorted(set(_OPS_ID_RE.findall(collapsed)))
        prefix = f"Entities[{', '.join(ops_ids)}]: " if ops_ids else ""
        fact = f"{prefix}{collapsed}"
        if len(fact) > self._max_fact_chars:
            fact = f"{fact[: self._max_fact_chars - 3]}..."
        return fact

    async def _consolidate_and_persist(
        self,
        session_id: str,
        user_id: str,
        transcript_text: str,
        fact_type: str,
    ) -> Dict[str, Any]:
        self._ensure_database_ready()
        content_redacted = self._extract_concise_fact(transcript_text)
        created_at = datetime.now(timezone.utc).isoformat()

        async with aiosqlite.connect(str(self._db_path)) as conn:
            cursor = await conn.execute(
                """
                INSERT INTO memory_facts (
                    session_id, user_id, fact_type, content_redacted, created_at
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (session_id, user_id, fact_type, content_redacted, created_at),
            )
            await conn.commit()
            fact_id = cursor.lastrowid

        logger.info(
            "memory_fact_consolidated",
            fact_id=fact_id,
            session_id=session_id,
            user_id=user_id,
            fact_type=fact_type,
            content_length=len(content_redacted),
        )
        return {
            "id": fact_id,
            "session_id": session_id,
            "user_id": user_id,
            "fact_type": fact_type,
            "content_redacted": content_redacted,
            "created_at": created_at,
        }

    def schedule_consolidation(
        self,
        session_id: str,
        user_id: str,
        transcript_text: str,
        fact_type: str = "turn_summary",
    ) -> asyncio.Task:
        """Schedule non-blocking memory consolidation on the running asyncio event loop.

        Returns immediately with the created ``asyncio.Task`` without awaiting
        the database write so UI/agent turns are never blocked.

        Args:
            session_id: Active ADK session identifier.
            user_id: Active operator/user identifier.
            transcript_text: Raw turn or interaction text to summarize and scrub.
            fact_type: Classification label (default ``"turn_summary"``).

        Returns:
            The background ``asyncio.Task`` handle.
        """
        task = asyncio.create_task(
            self._consolidate_and_persist(
                session_id=session_id,
                user_id=user_id,
                transcript_text=transcript_text,
                fact_type=fact_type,
            )
        )
        self._pending_tasks.add(task)
        task.add_done_callback(self._pending_tasks.discard)
        return task

    async def await_pending(self) -> List[Dict[str, Any]]:
        """Await all currently scheduled background consolidation tasks."""
        if not self._pending_tasks:
            return []
        tasks = list(self._pending_tasks)
        results = await asyncio.gather(*tasks)
        return list(results)

    def fetch_recent_facts(
        self,
        session_id: Optional[str] = None,
        user_id: Optional[str] = None,
        limit: int = 10,
    ) -> List[Dict[str, Any]]:
        """Fetch recent PII-scrubbed facts from the ``memory_facts`` table.

        Args:
            session_id: Optional session filter.
            user_id: Optional user filter.
            limit: Maximum number of rows to return (newest first).

        Returns:
            List of dictionaries describing stored ``memory_facts`` records.
        """
        self._ensure_database_ready()
        safe_limit = max(1, int(limit))

        clauses: List[str] = []
        params: List[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if user_id is not None:
            clauses.append("user_id = ?")
            params.append(user_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        query = (
            "SELECT id, session_id, user_id, fact_type, content_redacted, created_at "
            f"FROM memory_facts {where_sql} ORDER BY id DESC LIMIT ?"
        )
        params.append(safe_limit)

        conn = sqlite3.connect(str(self._db_path))
        conn.row_factory = sqlite3.Row
        try:
            rows = conn.execute(query, params).fetchall()
        finally:
            conn.close()

        return [
            {
                "id": int(row["id"]),
                "session_id": str(row["session_id"]),
                "user_id": str(row["user_id"]),
                "fact_type": str(row["fact_type"]),
                "content_redacted": str(row["content_redacted"]),
                "created_at": str(row["created_at"]),
            }
            for row in rows
        ]
