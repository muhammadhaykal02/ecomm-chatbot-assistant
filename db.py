"""
File: db.py
Phase 7 — Persistent conversation memory with SQLite.

SQLite is a database that lives in ONE ordinary file (chat.db).
Python includes the sqlite3 module in its standard library, so there is
nothing to pip install.
"""

import sqlite3
from pathlib import Path

# The database file lives next to our code, in the project folder.
# It's created automatically the first time we connect.
DB_FILE = Path(__file__).resolve().parent / "chat.db"

# Cap per session, same idea as Phase 5: 20 messages = 10 exchanges.
MAX_HISTORY = 20


def get_connection() -> sqlite3.Connection:
    """Open a connection to the database file.

    check_same_thread=False: FastAPI may handle requests on different
    threads, and this tiny app only does quick, safe queries.
    """
    return sqlite3.connect(DB_FILE, check_same_thread=False)


def init_db() -> None:
    """Create the messages table if it doesn't exist yet.

    'IF NOT EXISTS' makes this safe to run on every startup —
    it NEVER wipes your existing conversations.
    """
    conn = get_connection()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS messages (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT NOT NULL,
                role TEXT NOT NULL,
                content TEXT NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
            """
        )
        # The index makes "give me everything for this session" fast,
        # even with thousands of conversations stored.
        conn.execute(
            "CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id)"
        )
        conn.commit()
    finally:
        conn.close()


def load_history(session_id: str) -> list[dict]:
    """Return a session's messages, oldest first, capped at MAX_HISTORY."""
    conn = get_connection()
    try:
        rows = conn.execute(
            "SELECT role, content FROM messages WHERE session_id = ? ORDER BY id",
            (session_id,),   # the ? placeholder protects against SQL injection
        ).fetchall()
    finally:
        conn.close()

    # Keep only the most recent MAX_HISTORY messages.
    return [{"role": role, "content": content} for role, content in rows[-MAX_HISTORY:]]


def save_message(session_id: str, role: str, content: str) -> None:
    """Append one message to a session's history."""
    conn = get_connection()
    try:
        conn.execute(
            "INSERT INTO messages (session_id, role, content) VALUES (?, ?, ?)",
            (session_id, role, content),
        )
        conn.commit()   # without this, the row wouldn't be written to disk
    finally:
        conn.close()


# Create the table as soon as this module is imported (i.e. at server start).
init_db()