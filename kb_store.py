"""SQLite Atomic Knowledge Store (Source of Truth).

Core capabilities:
1. Immutable atomic knowledge entries (rules/facts) with metadata & deduplication hash.
2. Full-text search index (SQLite FTS5) synchronized automatically via DB triggers.
3. Non-destructive version superseding (`status = 'superseded'`, `superseded_by = new_id`)
   so outdated rules never conflict with active rules while remaining traceable.
4. Visibility separation (`public` vs `internal`) for role-based access & privacy isolation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DB_PATH = BASE_DIR / "kb.db"


def now_iso() -> str:
    return datetime.now().strftime("%Y-%m-%dT%H:%M:%S")


def compute_content_hash(category: str, subkey: str, title: str, content: str) -> str:
    raw = f"{category.strip().lower()}|{subkey.strip().lower()}|{title.strip()}|{content.strip()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def get_conn(db_path: Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    _init_schema(conn)
    return conn


def _init_schema(conn: sqlite3.Connection) -> None:
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS entries (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            code TEXT UNIQUE,
            category TEXT NOT NULL,
            subkey TEXT DEFAULT '',
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            source TEXT DEFAULT '',
            visibility TEXT NOT NULL DEFAULT 'public',   -- 'public' | 'internal'
            effective_date TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'active',       -- 'active' | 'superseded'
            superseded_by INTEGER,
            content_hash TEXT UNIQUE NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_entries_filter
            ON entries(status, visibility, category, effective_date DESC);

        CREATE VIRTUAL TABLE IF NOT EXISTS entries_fts USING fts5(
            title,
            content,
            category,
            subkey,
            content='entries',
            content_rowid='id'
        );

        CREATE TRIGGER IF NOT EXISTS entries_ai AFTER INSERT ON entries BEGIN
            INSERT INTO entries_fts(rowid, title, content, category, subkey)
            VALUES (new.id, new.title, new.content, new.category, new.subkey);
        END;

        CREATE TRIGGER IF NOT EXISTS entries_ad AFTER DELETE ON entries BEGIN
            INSERT INTO entries_fts(entries_fts, rowid, title, content, category, subkey)
            VALUES ('delete', old.id, old.title, old.content, old.category, old.subkey);
        END;

        CREATE TRIGGER IF NOT EXISTS entries_au AFTER UPDATE ON entries BEGIN
            INSERT INTO entries_fts(entries_fts, rowid, title, content, category, subkey)
            VALUES ('delete', old.id, old.title, old.content, old.category, old.subkey);
            INSERT INTO entries_fts(rowid, title, content, category, subkey)
            VALUES (new.id, new.title, new.content, new.category, new.subkey);
        END;

        CREATE TABLE IF NOT EXISTS entry_embeddings (
            entry_id INTEGER PRIMARY KEY,
            model TEXT NOT NULL,
            dim INTEGER NOT NULL,
            vec BLOB NOT NULL,
            updated_at TEXT NOT NULL,
            FOREIGN KEY(entry_id) REFERENCES entries(id) ON DELETE CASCADE
        );
        """
    )
    conn.commit()


def add_entry(
    conn: sqlite3.Connection,
    *,
    code: str,
    category: str,
    title: str,
    content: str,
    subkey: str = "",
    source: str = "",
    visibility: str = "public",
    effective_date: str = "",
    supersede_code: str = "",
) -> Optional[int]:
    """Insert an atomic rule/fact. Optionally mark an older rule (by code) as superseded."""
    if visibility not in ("public", "internal"):
        raise ValueError(f"visibility must be 'public' or 'internal', got {visibility!r}")

    eff_date = effective_date or datetime.now().strftime("%Y-%m-%d")
    chash = compute_content_hash(category, subkey, title, content)

    existing = conn.execute(
        "SELECT id FROM entries WHERE code = ? OR content_hash = ?",
        (code, chash),
    ).fetchone()
    if existing:
        return int(existing["id"])

    cur = conn.execute(
        """
        INSERT INTO entries (
            code, category, subkey, title, content, source,
            visibility, effective_date, status, content_hash, created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)
        """,
        (code, category, subkey, title, content, source, visibility, eff_date, chash, now_iso()),
    )
    new_id = int(cur.lastrowid)

    if supersede_code.strip():
        conn.execute(
            """
            UPDATE entries
            SET status = 'superseded', superseded_by = ?
            WHERE code = ? AND id != ?
            """,
            (new_id, supersede_code.strip(), new_id),
        )

    conn.commit()
    return new_id


def import_json(json_path: Path, db_path: Path = DEFAULT_DB_PATH, reset: bool = False) -> Dict[str, int]:
    if reset and db_path.exists():
        db_path.unlink()
        for suffix in ("-wal", "-shm"):
            p = Path(str(db_path) + suffix)
            if p.exists():
                p.unlink()

    records = json.loads(json_path.read_text(encoding="utf-8"))
    conn = get_conn(db_path)
    inserted = 0
    try:
        for item in records:
            before = conn.execute("SELECT COUNT(*) AS c FROM entries").fetchone()["c"]
            add_entry(
                conn,
                code=item["code"],
                category=item["category"],
                subkey=item.get("subkey", ""),
                title=item["title"],
                content=item["content"],
                source=item.get("source", ""),
                visibility=item.get("visibility", "public"),
                effective_date=item["effective_date"],
                supersede_code=item.get("supersedes", ""),
            )
            after = conn.execute("SELECT COUNT(*) AS c FROM entries").fetchone()["c"]
            if after > before:
                inserted += 1

        summary = get_status(conn)
        summary["newly_inserted"] = inserted
        return summary
    finally:
        conn.close()


def get_status(conn: sqlite3.Connection) -> Dict[str, Any]:
    return {
        "total_entries": conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0],
        "active_public": conn.execute(
            "SELECT COUNT(*) FROM entries WHERE status='active' AND visibility='public'"
        ).fetchone()[0],
        "active_internal": conn.execute(
            "SELECT COUNT(*) FROM entries WHERE status='active' AND visibility='internal'"
        ).fetchone()[0],
        "superseded": conn.execute(
            "SELECT COUNT(*) FROM entries WHERE status='superseded'"
        ).fetchone()[0],
        "indexed_embeddings": conn.execute("SELECT COUNT(*) FROM entry_embeddings").fetchone()[0],
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="SQLite Atomic Knowledge Store CLI")
    parser.add_argument("--db", default=str(DEFAULT_DB_PATH), help="Path to SQLite database")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_imp = sub.add_parser("import", help="Import rules from a JSON file")
    p_imp.add_argument("json_file", help="Path to JSON dataset")
    p_imp.add_argument("--reset", action="store_true", help="Recreate DB from scratch")

    sub.add_parser("status", help="Show database statistics")

    args = parser.parse_args()
    db_path = Path(args.db)

    if args.cmd == "import":
        res = import_json(Path(args.json_file), db_path=db_path, reset=args.reset)
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "status":
        conn = get_conn(db_path)
        try:
            print(json.dumps(get_status(conn), ensure_ascii=False, indent=2))
        finally:
            conn.close()
        return 0

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
