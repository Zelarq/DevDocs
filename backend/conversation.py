"""SQLite-backed conversational session history and safe follow-up contextualization."""

from __future__ import annotations

import re
import sqlite3
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

_REFERENTIAL_RE = re.compile(
    r"\b(it|its|that|this|these|those|they|them|their|above|previous|same|what about|how about)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ConversationTurn:
    """A single turn in a session's conversation history."""

    session_id: str
    role: str
    content: str
    created_at: str


class ConversationManager:
    """Manages isolated session conversation histories in SQLite."""

    def __init__(self, db_path: Path, max_history_turns: int = 6) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.max_history_turns = max_history_turns
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_conv_session ON conversation_turns(session_id, id)"
            )
            conn.commit()

    def add_turn(self, session_id: str, role: str, content: str) -> None:
        """Append a turn to the given session_id."""
        if not session_id.strip():
            raise ValueError("session_id must not be empty.")
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO conversation_turns (session_id, role, content, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (session_id.strip(), role, content.strip(), now),
            )
            conn.commit()

    def get_history(self, session_id: str, limit: int | None = None) -> list[ConversationTurn]:
        """Return recent turns for session_id in chronological order."""
        lim = limit or self.max_history_turns
        with self._connect() as conn:
            rows = conn.execute(
                """
                SELECT session_id, role, content, created_at
                FROM conversation_turns
                WHERE session_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (session_id.strip(), lim),
            ).fetchall()
        turns = [
            ConversationTurn(
                session_id=r[0],
                role=r[1],
                content=r[2],
                created_at=r[3],
            )
            for r in reversed(rows)
        ]
        return turns

    def list_sessions(self) -> list[str]:
        """List distinct session IDs stored in SQLite."""
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT DISTINCT session_id FROM conversation_turns ORDER BY session_id"
            ).fetchall()
        return [str(r[0]) for r in rows]

    def clear_session(self, session_id: str) -> None:
        """Delete all turns for a given session_id."""
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM conversation_turns WHERE session_id = ?",
                (session_id.strip(),),
            )
            conn.commit()

    def contextualize_query(self, session_id: str, question: str) -> str:
        """Expand referential follow-up questions with recent user context only when needed.

        Avoids contaminating standalone technical queries with unrelated prior turns.
        """
        cleaned = question.strip()
        history = self.get_history(session_id, limit=4)
        if not history:
            return cleaned

        is_referential = bool(_REFERENTIAL_RE.search(cleaned)) or len(cleaned.split()) <= 5
        if not is_referential:
            return cleaned

        user_turns = [t.content for t in history if t.role == "user"]
        if not user_turns:
            return cleaned

        last_topic = user_turns[-1][:180]
        return f"{last_topic} | Follow-up: {cleaned}"
