"""SQLite-backed project memory."""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator


class MemoryStore:
    """Persist searchable project facts in the current workspace."""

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
