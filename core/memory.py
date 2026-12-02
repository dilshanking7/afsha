"""SQLite-backed project memory."""

from __future__ import annotations

import os
import re
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

MAX_ARCHIVED_EXCHANGES = 500
_MAX_CONVERSATION_CHARS = 20_000
_SECRET_PATTERNS = (
    re.compile(r"(?i)\b(api[_ -]?key|token|password|secret)\s*[:=]\s*[^\s,;]+"),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._~+/-]+=*"),
    re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9-]{20,})\b"),
)


class MemoryStore:
    """Persist searchable project facts and bounded conversation history."""

    def __init__(self, path: str | Path | None = None) -> None:
        configured_dir = os.getenv("AFSHA_MEMORY_DIR")
        if path is not None:
            self.path = Path(path).expanduser().resolve()
        elif configured_dir:
            memory_dir = Path(configured_dir).expanduser()
            self.path = (
                memory_dir if memory_dir.suffix in {".db", ".sqlite", ".sqlite3"}
                else memory_dir / "memory.sqlite3"
            ).resolve()
        else:
            self.path = (Path.cwd() / ".afsha_memory" / "memory.sqlite3").resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._initialize()

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=5)
        connection.row_factory = sqlite3.Row
        return connection

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        connection = self._connect()
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def _initialize(self) -> None:
        with self._connection() as connection:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS memories (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    category TEXT NOT NULL DEFAULT 'general',
                    content TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            connection.execute(
                "CREATE INDEX IF NOT EXISTS memories_category_idx ON memories(category)"
            )
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS conversation_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_message TEXT NOT NULL,
                    assistant_message TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def save(self, content: str, category: str = "general") -> int:
        content = content.strip()
        category = category.strip() or "general"
        if not content:
            raise ValueError("Memory content cannot be empty.")
        if len(content) > 20_000:
            raise ValueError("Memory content must be 20,000 characters or fewer.")
        if len(category) > 100:
            raise ValueError("Memory category must be 100 characters or fewer.")
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO memories(category, content, created_at, updated_at) VALUES (?, ?, ?, ?)",
                (category, content, now, now),
            )
            return int(cursor.lastrowid)

    def recall(
        self,
        query: str = "",
        category: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, str | int]]:
        if not 1 <= limit <= 50:
            raise ValueError("Memory result limit must be between 1 and 50.")
        conditions: list[str] = []
        values: list[str | int] = []
        if query.strip():
            conditions.append("content LIKE ? COLLATE NOCASE")
            values.append(f"%{query.strip()}%")
        if category and category.strip():
            conditions.append("category = ? COLLATE NOCASE")
            values.append(category.strip())
        where = f"WHERE {' AND '.join(conditions)}" if conditions else ""
        values.append(limit)
        with self._connection() as connection:
            rows = connection.execute(
                f"""
                SELECT id, category, content, created_at
                FROM memories {where}
                ORDER BY id DESC LIMIT ?
                """,
                values,
            ).fetchall()
        return [dict(row) for row in rows]

    def archive_exchange(self, user_message: str, assistant_message: str) -> int:
        """Store a redacted user/assistant exchange and prune beyond the workspace cap."""
        messages = [
            self._safe_conversation_text(user_message, "User message"),
            self._safe_conversation_text(assistant_message, "Assistant response"),
        ]
        now = datetime.now(timezone.utc).isoformat()
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO conversation_history(
                    user_message, assistant_message, created_at
                ) VALUES (?, ?, ?)
                """,
                (messages[0], messages[1], now),
            )
            connection.execute(
                """
                DELETE FROM conversation_history
                WHERE id NOT IN (
                    SELECT id FROM conversation_history ORDER BY id DESC LIMIT ?
                )
                """,
                (MAX_ARCHIVED_EXCHANGES,),
            )
            return int(cursor.lastrowid)

    def recent_conversation(self, limit: int = 12) -> list[dict[str, str]]:
        """Return recent archived exchanges as model conversation messages."""
        if not 1 <= limit <= 50:
            raise ValueError("Conversation result limit must be between 1 and 50.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT user_message, assistant_message
                FROM conversation_history ORDER BY id DESC LIMIT ?
                """,
                (limit,),
            ).fetchall()
        messages: list[dict[str, str]] = []
        for row in reversed(rows):
            messages.extend(
                (
                    {"role": "user", "content": row["user_message"]},
                    {"role": "assistant", "content": row["assistant_message"]},
                )
            )
        return messages

    def search_conversation_history(
        self,
        query: str = "",
        limit: int = 10,
    ) -> list[dict[str, str | int]]:
        """Search the bounded workspace archive, preferring messages with more matches."""
        if not 1 <= limit <= 50:
            raise ValueError("Conversation result limit must be between 1 and 50.")
        terms = set(re.findall(r"[\w'-]{3,}", query.casefold()))
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, user_message, assistant_message, created_at
                FROM conversation_history ORDER BY id DESC LIMIT ?
                """,
                (MAX_ARCHIVED_EXCHANGES,),
            ).fetchall()
        ranked: list[tuple[int, int, dict[str, str | int]]] = []
        for index, row in enumerate(rows):
            user_message = str(row["user_message"])
            assistant_message = str(row["assistant_message"])
            combined = f"{user_message} {assistant_message}".casefold()
            score = sum(term in combined for term in terms)
            if not terms:
                score = 1
            if score:
                ranked.append(
                    (
                        score,
                        -index,
                        {
                            "id": int(row["id"]),
                            "user_message": user_message,
                            "assistant_message": assistant_message,
                            "created_at": str(row["created_at"]),
                        },
                    )
                )
        ranked.sort(key=lambda result: (result[0], result[1]), reverse=True)
        return [result[2] for result in ranked[:limit]]

    def forget_conversation_history(self, query: str | None = None) -> int:
        """Delete all archived exchanges or those containing every query term."""
        if query is None or query.strip().casefold() == "all":
            with self._connection() as connection:
                cursor = connection.execute("DELETE FROM conversation_history")
                return cursor.rowcount

        terms = set(re.findall(r"[\w'-]{3,}", query.casefold()))
        if not terms:
            raise ValueError("Provide at least one search term of 3 or more characters.")
        with self._connection() as connection:
            rows = connection.execute(
                """
                SELECT id, user_message, assistant_message
                FROM conversation_history
                """
            ).fetchall()
            matching_ids = [
                int(row["id"])
                for row in rows
                if all(
                    term in f"{row['user_message']} {row['assistant_message']}".casefold()
                    for term in terms
                )
            ]
            if not matching_ids:
                return 0
            placeholders = ",".join("?" for _ in matching_ids)
            cursor = connection.execute(
                f"DELETE FROM conversation_history WHERE id IN ({placeholders})",
                matching_ids,
            )
            return cursor.rowcount

    @staticmethod
    def _safe_conversation_text(value: str, field: str) -> str:
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"{field} must be a non-empty string.")
        cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", value).strip()
        if len(cleaned) > _MAX_CONVERSATION_CHARS:
            raise ValueError(
                f"{field} must be {_MAX_CONVERSATION_CHARS} characters or fewer."
            )
        for pattern in _SECRET_PATTERNS:
            cleaned = pattern.sub("[REDACTED]", cleaned)
        return cleaned


def save_memory(content: str, category: str = "general") -> str:
    """Save an important fact, project detail, or user preference."""
    memory_id = MemoryStore().save(content, category)
    return f"Saved memory {memory_id} in category {category.strip() or 'general'}."


def recall_memory(
    query: str = "",
    category: str | None = None,
    limit: int = 10,
) -> list[dict[str, str | int]]:
    """Recall recent memories, optionally filtered by text and category."""
    return MemoryStore().recall(query=query, category=category, limit=limit)
