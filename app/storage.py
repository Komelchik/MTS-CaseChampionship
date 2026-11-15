"""Хранилище диалогов и заявок (SQLite). Сохраняются все сессии, в том числе без заявки."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    title TEXT DEFAULT '',
    state TEXT DEFAULT '{}'
);
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    meta TEXT DEFAULT '{}',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id, id);
CREATE TABLE IF NOT EXISTS leads (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    name TEXT, phone TEXT, company TEXT,
    summary TEXT DEFAULT '{}',
    status TEXT DEFAULT 'new',
    created_at REAL NOT NULL
);
"""


class Storage:
    def __init__(self, path: str):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript(SCHEMA)
            self.db.commit()

    # ---- сессии
    def create_session(self) -> str:
        sid = uuid.uuid4().hex[:12]
        now = time.time()
        with self.lock:
            self.db.execute("INSERT INTO sessions (id, created_at, updated_at) VALUES (?, ?, ?)", (sid, now, now))
            self.db.commit()
        return sid

    def session(self, sid: str) -> dict | None:
        with self.lock:
            row = self.db.execute("SELECT * FROM sessions WHERE id = ?", (sid,)).fetchone()
        if not row:
            return None
        out = dict(row)
        out["state"] = json.loads(out["state"] or "{}")
        return out

    def save_state(self, sid: str, state: dict):
        with self.lock:
            self.db.execute("UPDATE sessions SET state = ?, updated_at = ? WHERE id = ?",
                            (json.dumps(state, ensure_ascii=False), time.time(), sid))
            self.db.commit()

    def list_sessions(self, limit: int = 200) -> list[dict]:
        with self.lock:
            rows = self.db.execute("""
                SELECT s.id, s.created_at, s.updated_at, s.title,
                       (SELECT COUNT(*) FROM messages m WHERE m.session_id = s.id) AS messages,
                       (SELECT COUNT(*) FROM leads l WHERE l.session_id = s.id) AS leads
                FROM sessions s ORDER BY s.updated_at DESC LIMIT ?""", (limit,)).fetchall()
        return [dict(r) for r in rows]

    # ---- сообщения
    def add_message(self, sid: str, role: str, content: str, meta: dict | None = None) -> int:
        now = time.time()
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO messages (session_id, role, content, meta, created_at) VALUES (?, ?, ?, ?, ?)",
                (sid, role, content, json.dumps(meta or {}, ensure_ascii=False), now))
            if role == "user":
                self.db.execute("UPDATE sessions SET title = ? WHERE id = ? AND title = ''", (content[:80], sid))
            self.db.execute("UPDATE sessions SET updated_at = ? WHERE id = ?", (now, sid))
            self.db.commit()
            return cur.lastrowid

    def messages(self, sid: str) -> list[dict]:
        with self.lock:
            rows = self.db.execute("SELECT * FROM messages WHERE session_id = ? ORDER BY id", (sid,)).fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["meta"] = json.loads(d["meta"] or "{}")
            out.append(d)
        return out

    # ---- заявки
    def add_lead(self, sid: str, name: str, phone: str, company: str, summary: dict) -> int:
        with self.lock:
            cur = self.db.execute(
                "INSERT INTO leads (session_id, name, phone, company, summary, created_at) VALUES (?, ?, ?, ?, ?, ?)",
                (sid, name, phone, company, json.dumps(summary, ensure_ascii=False), time.time()))
            self.db.commit()
            return cur.lastrowid

    def leads(self, sid: str | None = None) -> list[dict]:
        with self.lock:
            if sid:
                rows = self.db.execute("SELECT * FROM leads WHERE session_id = ? ORDER BY id DESC", (sid,)).fetchall()
            else:
                rows = self.db.execute("SELECT * FROM leads ORDER BY id DESC").fetchall()
        out = []
        for r in rows:
            d = dict(r)
            d["summary"] = json.loads(d["summary"] or "{}")
            out.append(d)
        return out
