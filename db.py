"""
db.py — SQLite untuk daftar dokumen dan riwayat analisis.
Satu berkas (data/app.db), tidak perlu server database.
"""

import json
import os
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime
from typing import List, Optional

import config

_lock = threading.RLock()


@contextmanager
def _tx():
    with _lock:
        conn = sqlite3.connect(config.DB_PATH, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def init():
    os.makedirs(config.DATA_DIR, exist_ok=True)
    with _tx() as c:
        c.executescript(
            """
            CREATE TABLE IF NOT EXISTS documents (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                sha1 TEXT NOT NULL,
                title TEXT DEFAULT '',
                num_chars INTEGER NOT NULL,
                num_pages INTEGER DEFAULT 0,
                uploaded_at TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS analyses (
                id TEXT PRIMARY KEY,
                query TEXT NOT NULL,
                answer TEXT NOT NULL,
                sources TEXT NOT NULL,
                doc_ids TEXT NOT NULL,
                settings TEXT NOT NULL,
                elapsed REAL DEFAULT 0,
                status TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )


# ------------------------------------------------------------------ dokumen
def add_document(doc: dict):
    with _tx() as c:
        c.execute(
            "INSERT INTO documents (id, filename, sha1, title, num_chars, num_pages, uploaded_at) "
            "VALUES (:id, :filename, :sha1, :title, :num_chars, :num_pages, :uploaded_at)",
            doc,
        )


def list_documents() -> List[dict]:
    with _tx() as c:
        rows = c.execute("SELECT * FROM documents ORDER BY uploaded_at, filename").fetchall()
    return [dict(r) for r in rows]


def get_document(doc_id: str) -> Optional[dict]:
    with _tx() as c:
        r = c.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    return dict(r) if r else None


def find_by_sha1(sha1: str) -> Optional[dict]:
    with _tx() as c:
        r = c.execute("SELECT * FROM documents WHERE sha1 = ?", (sha1,)).fetchone()
    return dict(r) if r else None


def delete_document(doc_id: str):
    with _tx() as c:
        c.execute("DELETE FROM documents WHERE id = ?", (doc_id,))


# ------------------------------------------------------------------ riwayat
def save_analysis(a: dict):
    with _tx() as c:
        c.execute(
            "INSERT OR REPLACE INTO analyses "
            "(id, query, answer, sources, doc_ids, settings, elapsed, status, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                a["id"], a["query"], a["answer"],
                json.dumps(a["sources"], ensure_ascii=False),
                json.dumps(a["doc_ids"]),
                json.dumps(a["settings"]),
                a["elapsed"], a["status"], a["created_at"],
            ),
        )


def _row_to_analysis(r) -> dict:
    d = dict(r)
    d["sources"] = json.loads(d["sources"])
    d["doc_ids"] = json.loads(d["doc_ids"])
    d["settings"] = json.loads(d["settings"])
    return d


def list_analyses(search: str = "") -> List[dict]:
    with _tx() as c:
        if search:
            like = f"%{search}%"
            rows = c.execute(
                "SELECT id, query, status, created_at, sources FROM analyses "
                "WHERE query LIKE ? OR answer LIKE ? ORDER BY created_at DESC",
                (like, like),
            ).fetchall()
        else:
            rows = c.execute(
                "SELECT id, query, status, created_at, sources FROM analyses ORDER BY created_at DESC"
            ).fetchall()
    out = []
    for r in rows:
        out.append({
            "id": r["id"], "query": r["query"], "status": r["status"],
            "created_at": r["created_at"], "num_sources": len(json.loads(r["sources"])),
        })
    return out


def get_analysis(analysis_id: str) -> Optional[dict]:
    with _tx() as c:
        r = c.execute("SELECT * FROM analyses WHERE id = ?", (analysis_id,)).fetchone()
    return _row_to_analysis(r) if r else None


def delete_analysis(analysis_id: str) -> bool:
    with _tx() as c:
        cur = c.execute("DELETE FROM analyses WHERE id = ?", (analysis_id,))
        return cur.rowcount > 0
