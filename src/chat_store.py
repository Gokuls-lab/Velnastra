"""SQLite persistence for the separate chat page; independent of firewall analytics."""
from contextlib import closing
from datetime import datetime, timezone
import json
import sqlite3
import uuid

from src.config import CHAT_DB, DATA_DIR


def _connect():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    CHAT_DB.parent.mkdir(parents=True, exist_ok=True)
    return sqlite3.connect(CHAT_DB, timeout=30)


def init_db():
    with closing(_connect()) as conn, conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS conversations (
                id TEXT PRIMARY KEY, created_at TEXT
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS messages (
                id TEXT PRIMARY KEY, conversation_id TEXT NOT NULL,
                role TEXT NOT NULL, content TEXT NOT NULL,
                blocked INTEGER DEFAULT 0, probability REAL,
                handled_by TEXT, details TEXT, created_at TEXT
            )
        """)
        columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)")}
        if "details" not in columns:
            conn.execute("ALTER TABLE messages ADD COLUMN details TEXT")
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_messages_conversation
            ON messages (conversation_id, created_at)
        """)


def ensure_conversation(conversation_id):
    with closing(_connect()) as conn, conn:
        conn.execute(
            "INSERT OR IGNORE INTO conversations (id, created_at) VALUES (?, ?)",
            (conversation_id, datetime.now(timezone.utc).isoformat()),
        )


def add_message(conversation_id, role, content, blocked=False,
                probability=None, handled_by=None, details=None):
    with closing(_connect()) as conn, conn:
        conn.execute(
            """INSERT INTO messages
               (id, conversation_id, role, content, blocked, probability, handled_by, details, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (str(uuid.uuid4()), conversation_id, role, content,
             int(bool(blocked)), probability, handled_by,
             json.dumps(details) if details else None,
             datetime.now(timezone.utc).isoformat()),
        )


def get_conversation(conversation_id):
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT id, role, content, blocked, probability, handled_by, details
               FROM messages WHERE conversation_id = ? ORDER BY created_at, rowid""",
            (conversation_id,),
        ).fetchall()
    messages = []
    for row in rows:
        message = dict(row)
        if message.get("details"):
            try:
                message["details"] = json.loads(message["details"])
            except ValueError:
                message["details"] = None
        messages.append(message)
    return {"id": conversation_id, "messages": messages}


def get_history(conversation_id, limit=30):
    with closing(_connect()) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """SELECT role, content FROM messages
               WHERE conversation_id = ? AND blocked = 0
               ORDER BY created_at DESC, rowid DESC LIMIT ?""",
            (conversation_id, limit),
        ).fetchall()
    return [{"role": row["role"], "content": row["content"]} for row in reversed(rows)]


init_db()
