"""Local SQLite store for Firebase-authenticated user profiles, settings, and prompt history."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import closing, contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "app_users.db"


class AuthStore:
    """Thread-safe local SQLite store keyed by Firebase UID."""

    def __init__(self, db_path: Path = DEFAULT_DB_PATH) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        return conn

    @contextmanager
    def _transaction(self) -> Iterator[sqlite3.Connection]:
        """Serialize SQLite access, commit cleanly, and always close connections."""
        with self._lock, closing(self._connect()) as conn, conn:
            yield conn

    def _init_schema(self) -> None:
        with self._transaction() as conn:
            conn.execute("PRAGMA journal_mode = WAL")
            # Recreate user-profile table keyed by Firebase UID if an earlier non-Firebase table existed.
            cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(users)").fetchall()
            }
            if cols and "firebase_uid" not in cols:
                conn.executescript("DROP TABLE IF EXISTS history; DROP TABLE IF EXISTS sessions; DROP TABLE IF EXISTS users;")

            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    firebase_uid TEXT NOT NULL UNIQUE,
                    email TEXT NOT NULL DEFAULT '',
                    display_name TEXT NOT NULL DEFAULT '',
                    temperature REAL NOT NULL DEFAULT 0.4,
                    max_new_tokens INTEGER NOT NULL DEFAULT 340,
                    created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL DEFAULT '',
                    user_input TEXT NOT NULL,
                    generated_prompt TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    request_id TEXT NOT NULL DEFAULT ''
                );
                """
            )
            hist_cols = {
                r["name"] for r in conn.execute("PRAGMA table_info(history)").fetchall()
            }
            if hist_cols and "title" not in hist_cols:
                conn.execute("ALTER TABLE history ADD COLUMN title TEXT NOT NULL DEFAULT ''")
            if hist_cols and "request_id" not in hist_cols:
                conn.execute("ALTER TABLE history ADD COLUMN request_id TEXT NOT NULL DEFAULT ''")
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_user_req ON history(user_id, request_id)"
            )

    def upsert_firebase_user(
        self, firebase_uid: str, email: str = "", display_name: str = ""
    ) -> dict[str, Any]:
        """Find or create a local profile row for an authenticated Firebase UID."""
        clean_name = (display_name or email.split("@")[0] or "User").strip()
        now = datetime.now(timezone.utc).isoformat()

        with self._transaction() as conn:
            row = conn.execute(
                "SELECT id, firebase_uid, email, display_name, temperature, max_new_tokens FROM users WHERE firebase_uid = ?",
                (firebase_uid,),
            ).fetchone()

            if row is None:
                cur = conn.execute(
                    "INSERT INTO users (firebase_uid, email, display_name, created_at) VALUES (?, ?, ?, ?)",
                    (firebase_uid, email, clean_name, now),
                )
                user_id = int(cur.lastrowid)
                return self._format_user(user_id, firebase_uid, email, clean_name, 0.4, 340)

            # Sync latest email/display_name if Firebase profile updated.
            new_email = email or str(row["email"])
            new_name = (display_name or str(row["display_name"]) or clean_name).strip()
            if new_email != row["email"] or new_name != row["display_name"]:
                conn.execute(
                    "UPDATE users SET email = ?, display_name = ? WHERE id = ?",
                    (new_email, new_name, row["id"]),
                )

            return self._format_user(
                int(row["id"]),
                str(row["firebase_uid"]),
                new_email,
                new_name,
                float(row["temperature"]),
                int(row["max_new_tokens"]),
            )

    def update_settings(
        self,
        user_id: int,
        temperature: float,
        max_new_tokens: int,
        display_name: str | None = None,
    ) -> dict[str, Any]:
        temp = max(0.0, min(0.9, round(float(temperature), 2)))
        max_tok = max(128, min(512, int(max_new_tokens)))
        clean_name = display_name.strip() if display_name is not None else ""
        with self._transaction() as conn:
            if clean_name:
                conn.execute(
                    "UPDATE users SET temperature = ?, max_new_tokens = ?, display_name = ? WHERE id = ?",
                    (temp, max_tok, clean_name, user_id),
                )
            else:
                conn.execute(
                    "UPDATE users SET temperature = ?, max_new_tokens = ? WHERE id = ?",
                    (temp, max_tok, user_id),
                )
        result: dict[str, Any] = {"temperature": temp, "max_new_tokens": max_tok}
        if clean_name:
            result["display_name"] = clean_name
        return result

    def add_history(
        self,
        user_id: int,
        user_input: str,
        generated_prompt: str,
        request_id: str | None = None,
    ) -> dict[str, Any]:
        now = datetime.now(timezone.utc).isoformat()
        clean_input = user_input.strip()
        clean_prompt = generated_prompt.strip()
        clean_req_id = (request_id or "").strip()
        if not clean_input or not clean_prompt:
            raise ValueError("Cannot save empty prompt or output to history.")
        with self._transaction() as conn:
            if clean_req_id:
                existing = conn.execute(
                    """
                    SELECT id, title, user_input, generated_prompt, created_at
                    FROM history
                    WHERE user_id = ? AND request_id = ?
                    LIMIT 1
                    """,
                    (user_id, clean_req_id),
                ).fetchone()
                if existing is not None:
                    return {
                        "id": int(existing["id"]),
                        "title": str(existing["title"]).strip() or str(existing["user_input"]),
                        "user_input": str(existing["user_input"]),
                        "generated_prompt": str(existing["generated_prompt"]),
                        "created_at": str(existing["created_at"]),
                    }
            cur = conn.execute(
                """
                INSERT INTO history (user_id, title, user_input, generated_prompt, created_at, request_id)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (user_id, clean_input, clean_input, clean_prompt, now, clean_req_id),
            )
            item_id = int(cur.lastrowid)
        return {
            "id": item_id,
            "title": clean_input,
            "user_input": clean_input,
            "generated_prompt": clean_prompt,
            "created_at": now,
        }

    def get_history(self, user_id: int, limit: int = 50) -> list[dict[str, Any]]:
        with self._transaction() as conn:
            rows = conn.execute(
                """
                SELECT id, title, user_input, generated_prompt, created_at
                FROM history
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, limit),
            ).fetchall()
        return [
            {
                "id": int(r["id"]),
                "title": (str(r["title"]).strip() or str(r["user_input"])),
                "user_input": str(r["user_input"]),
                "generated_prompt": str(r["generated_prompt"]),
                "created_at": str(r["created_at"]),
            }
            for r in rows
        ]

    def rename_history_item(self, user_id: int, item_id: int, new_title: str) -> dict[str, Any] | None:
        """Rename a single history entry owned by user_id."""
        clean_title = new_title.strip()
        if not clean_title:
            return None
        with self._transaction() as conn:
            cur = conn.execute(
                "UPDATE history SET title = ? WHERE id = ? AND user_id = ?",
                (clean_title, item_id, user_id),
            )
            if cur.rowcount == 0:
                return None
            row = conn.execute(
                "SELECT id, title, user_input, generated_prompt, created_at FROM history WHERE id = ? AND user_id = ?",
                (item_id, user_id),
            ).fetchone()
        if row is None:
            return None
        return {
            "id": int(row["id"]),
            "title": str(row["title"]).strip() or str(row["user_input"]),
            "user_input": str(row["user_input"]),
            "generated_prompt": str(row["generated_prompt"]),
            "created_at": str(row["created_at"]),
        }

    def delete_history_item(self, user_id: int, item_id: int) -> bool:
        """Delete a single history entry owned by user_id."""
        with self._transaction() as conn:
            cur = conn.execute(
                "DELETE FROM history WHERE id = ? AND user_id = ?",
                (item_id, user_id),
            )
            return cur.rowcount > 0

    def clear_history(self, user_id: int) -> None:
        with self._transaction() as conn:
            conn.execute("DELETE FROM history WHERE user_id = ?", (user_id,))

    @staticmethod
    def _format_user(
        user_id: int,
        firebase_uid: str,
        email: str,
        display_name: str,
        temperature: float,
        max_new_tokens: int,
    ) -> dict[str, Any]:
        return {
            "id": user_id,
            "uid": firebase_uid,
            "email": email,
            "username": display_name,
            "settings": {
                "temperature": temperature,
                "max_new_tokens": max_new_tokens,
            },
        }
