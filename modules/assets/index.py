"""
SQLite index for the asset library.

Files (blobs + JSON sidecars) are the source of truth; this index is a
derived cache that can be rebuilt with ``python -m modules.assets.cli rebuild``.
It provides server-side filtering, sorting, keyset pagination and lineage, so
the UI never loads the whole collection.

The connection is shared with a lock because the job runner ingests from a
worker thread while the API reads from the event loop.
"""

from __future__ import annotations

import base64
import json
import sqlite3
import threading
from pathlib import Path
from typing import Any, Iterable, Optional

#: Columns the API may sort by (whitelist; never interpolate raw input).
SORTABLE = {
    "created_at", "bytes", "duration_s", "width", "height", "seed", "filename",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS assets (
  id TEXT PRIMARY KEY,
  kind TEXT NOT NULL,
  path TEXT NOT NULL,
  filename TEXT NOT NULL,
  bytes INTEGER NOT NULL,
  mime TEXT NOT NULL,
  created_at TEXT NOT NULL,
  width INTEGER,
  height INTEGER,
  duration_s REAL,
  fps REAL,
  sample_rate INTEGER,
  channels INTEGER,
  model_id TEXT,
  model_family TEXT,
  seed INTEGER,
  steps INTEGER,
  guidance REAL,
  scheduler TEXT,
  strength REAL,
  text_encoder_id TEXT,
  safety_variant INTEGER,
  vae_id TEXT,
  refiner_id TEXT,
  prompt TEXT,
  pinned INTEGER NOT NULL DEFAULT 0,
  deleted_at TEXT,
  source TEXT,
  parameters_json TEXT NOT NULL,
  metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_assets_created ON assets(created_at, id);
CREATE INDEX IF NOT EXISTS idx_assets_kind ON assets(kind);
CREATE INDEX IF NOT EXISTS idx_assets_model ON assets(model_id);
CREATE INDEX IF NOT EXISTS idx_assets_seed ON assets(seed);
CREATE TABLE IF NOT EXISTS aliases (
  filename TEXT PRIMARY KEY,
  asset_id TEXT NOT NULL,
  created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
  child_id TEXT NOT NULL,
  parent_id TEXT NOT NULL,
  role TEXT,
  PRIMARY KEY (child_id, parent_id, role)
);
CREATE TABLE IF NOT EXISTS tags (
  asset_id TEXT NOT NULL,
  tag TEXT NOT NULL,
  PRIMARY KEY (asset_id, tag)
);
"""

_PARAM_COLUMNS = (
    "model_id", "model_family", "seed", "steps", "guidance", "scheduler",
    "strength", "text_encoder_id", "vae_id", "refiner_id",
)

#: Full-text search over prompts. External-content FTS5 with triggers; if the
#: SQLite build lacks FTS5 the index falls back to ``LIKE``.
_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS assets_fts
  USING fts5(prompt, content='assets', content_rowid='rowid');
CREATE TRIGGER IF NOT EXISTS assets_ai AFTER INSERT ON assets BEGIN
  INSERT INTO assets_fts(rowid, prompt) VALUES (new.rowid, new.prompt);
END;
CREATE TRIGGER IF NOT EXISTS assets_ad AFTER DELETE ON assets BEGIN
  INSERT INTO assets_fts(assets_fts, rowid, prompt)
    VALUES('delete', old.rowid, old.prompt);
END;
CREATE TRIGGER IF NOT EXISTS assets_au AFTER UPDATE ON assets BEGIN
  INSERT INTO assets_fts(assets_fts, rowid, prompt)
    VALUES('delete', old.rowid, old.prompt);
  INSERT INTO assets_fts(rowid, prompt) VALUES (new.rowid, new.prompt);
END;
"""


def _fts_query(q: str) -> Optional[str]:
    """Prefix-AND FTS5 query from free text; None if no usable terms."""
    import re

    terms = [t for t in re.split(r"[^0-9A-Za-z]+", q) if t]
    if not terms:
        return None
    return " AND ".join(f"{t}*" for t in terms)


def _encode_cursor(value: Any, asset_id: str) -> str:
    raw = json.dumps([value, asset_id], separators=(",", ":"))
    return base64.urlsafe_b64encode(raw.encode()).decode()


def _decode_cursor(cursor: str) -> tuple:
    raw = base64.urlsafe_b64decode(cursor.encode()).decode()
    return tuple(json.loads(raw))


def _bool(value: Any) -> int:
    return 1 if value else 0


class AssetIndex:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self.fts = False
        with self._lock:
            self._conn.executescript(_SCHEMA)
            self._conn.commit()
            try:
                self._conn.executescript(_FTS_SCHEMA)
                # Repopulate from the content table so pre-existing rows are
                # indexed (and the update/delete triggers stay consistent).
                self._conn.execute(
                    "INSERT INTO assets_fts(assets_fts) VALUES('rebuild')")
                self._conn.commit()
                self.fts = True
            except sqlite3.OperationalError:
                self.fts = False  # SQLite built without FTS5

    # ------------------------------------------------------------------ write
    def upsert(self, record: dict) -> None:
        params = record.get("parameters") or {}
        metadata = record.get("metadata") or {}
        row = {
            "id": record["id"],
            "kind": record["kind"],
            "path": record["path"],
            "filename": record["filename"],
            "bytes": record["bytes"],
            "mime": record["mime"],
            "created_at": record["created_at"],
            "width": record.get("width"),
            "height": record.get("height"),
            "duration_s": record.get("duration_s"),
            "fps": record.get("fps"),
            "sample_rate": record.get("sample_rate"),
            "channels": record.get("channels"),
            "model_id": params.get("model_id"),
            "model_family": params.get("model_family"),
            "seed": params.get("seed"),
            "steps": params.get("steps"),
            "guidance": params.get("guidance"),
            "scheduler": params.get("scheduler"),
            "strength": params.get("strength"),
            "text_encoder_id": params.get("text_encoder_id"),
            "safety_variant": _bool(params.get("safety_variant")),
            "vae_id": params.get("vae_id"),
            "refiner_id": params.get("refiner_id"),
            "prompt": params.get("prompt"),
            "pinned": _bool(record.get("pinned")),
            "deleted_at": record.get("deleted_at"),
            "source": record.get("source"),
            "parameters_json": json.dumps(params, sort_keys=True),
            "metadata_json": json.dumps(metadata, sort_keys=True),
        }
        columns = ", ".join(row)
        placeholders = ", ".join(f":{k}" for k in row)
        with self._lock:
            self._conn.execute(
                f"INSERT INTO assets ({columns}) VALUES ({placeholders}) "
                f"ON CONFLICT(id) DO UPDATE SET "
                + ", ".join(f"{k}=excluded.{k}" for k in row if k != "id"),
                row,
            )
            for parent in record.get("lineage") or ():
                self._conn.execute(
                    "INSERT OR IGNORE INTO edges(child_id, parent_id, role) "
                    "VALUES (?, ?, ?)",
                    (record["id"], parent, "input"),
                )
            for tag in record.get("tags") or ():
                self._conn.execute(
                    "INSERT OR IGNORE INTO tags(asset_id, tag) VALUES (?, ?)",
                    (record["id"], tag),
                )
            self._conn.commit()

    def add_alias(self, filename: str, asset_id: str, created_at: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO aliases(filename, asset_id, created_at) VALUES (?,?,?) "
                "ON CONFLICT(filename) DO UPDATE SET "
                "asset_id=excluded.asset_id, created_at=excluded.created_at",
                (filename, asset_id, created_at),
            )
            self._conn.commit()

    def set_pinned(self, asset_id: str, pinned: bool) -> None:
        with self._lock:
            self._conn.execute("UPDATE assets SET pinned=? WHERE id=?",
                               (_bool(pinned), asset_id))
            self._conn.commit()

    def set_deleted(self, asset_id: str, deleted_at: Optional[str]) -> None:
        with self._lock:
            self._conn.execute("UPDATE assets SET deleted_at=? WHERE id=?",
                               (deleted_at, asset_id))
            self._conn.commit()

    def add_tag(self, asset_id: str, tag: str) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT OR IGNORE INTO tags(asset_id, tag) VALUES (?,?)",
                (asset_id, tag))
            self._conn.commit()

    def remove_tag(self, asset_id: str, tag: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM tags WHERE asset_id=? AND tag=?",
                               (asset_id, tag))
            self._conn.commit()

    def delete(self, asset_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM assets WHERE id=?", (asset_id,))
            self._conn.execute("DELETE FROM aliases WHERE asset_id=?", (asset_id,))
            self._conn.execute(
                "DELETE FROM edges WHERE child_id=? OR parent_id=?",
                (asset_id, asset_id))
            self._conn.execute("DELETE FROM tags WHERE asset_id=?", (asset_id,))
            self._conn.commit()

    def clear(self) -> None:
        with self._lock:
            for table in ("assets", "aliases", "edges", "tags"):
                self._conn.execute(f"DELETE FROM {table}")
            self._conn.commit()

    # ------------------------------------------------------------------- read
    def _tags(self, asset_id: str) -> list[str]:
        rows = self._conn.execute(
            "SELECT tag FROM tags WHERE asset_id=? ORDER BY tag",
            (asset_id,)).fetchall()
        return [r["tag"] for r in rows]

    def _to_dict(self, row: sqlite3.Row) -> dict:
        record = {
            "id": row["id"],
            "kind": row["kind"],
            "path": row["path"],
            "filename": row["filename"],
            "bytes": row["bytes"],
            "mime": row["mime"],
            "created_at": row["created_at"],
            "width": row["width"],
            "height": row["height"],
            "duration_s": row["duration_s"],
            "fps": row["fps"],
            "sample_rate": row["sample_rate"],
            "channels": row["channels"],
            "parameters": json.loads(row["parameters_json"]),
            "metadata": json.loads(row["metadata_json"]),
            "pinned": bool(row["pinned"]),
            "deleted_at": row["deleted_at"],
            "source": row["source"],
            "tags": self._tags(row["id"]),
            "lineage": self.parents(row["id"]),
        }
        return record

    def get(self, asset_id: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM assets WHERE id=?", (asset_id,)).fetchone()
        return self._to_dict(row) if row else None

    def get_by_alias(self, filename: str) -> Optional[dict]:
        with self._lock:
            row = self._conn.execute(
                "SELECT a.* FROM aliases al JOIN assets a ON a.id = al.asset_id "
                "WHERE al.filename=?", (filename,)).fetchone()
        return self._to_dict(row) if row else None

    def parents(self, asset_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT parent_id FROM edges WHERE child_id=? ORDER BY parent_id",
                (asset_id,)).fetchall()
        return [r["parent_id"] for r in rows]

    def children(self, asset_id: str) -> list[str]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT child_id FROM edges WHERE parent_id=? ORDER BY child_id",
                (asset_id,)).fetchall()
        return [r["child_id"] for r in rows]

    def lineage(self, asset_id: str, max_depth: int = 8) -> dict:
        """Ancestors and descendants via breadth-first traversal."""
        def walk(step, limit):
            seen = {asset_id}
            frontier = [asset_id]
            levels: list[list[str]] = []
            for _ in range(max_depth):
                nxt: list[str] = []
                for node in frontier:
                    for other in step(node):
                        if other not in seen:
                            seen.add(other)
                            nxt.append(other)
                if not nxt:
                    break
                levels.append(nxt)
                frontier = nxt
            return levels

        return {
            "id": asset_id,
            "ancestors": walk(self.parents, max_depth),
            "descendants": walk(self.children, max_depth),
        }

    def list(self, *, q: Optional[str] = None, kind: Optional[str] = None,
             model_id: Optional[str] = None, tag: Optional[str] = None,
             seed: Optional[int] = None, include_deleted: bool = False,
             sort: str = "created_at:desc", limit: int = 50,
             cursor: Optional[str] = None) -> tuple[list[dict], Optional[str]]:
        try:
            column, _, direction = sort.partition(":")
        except ValueError:
            column, direction = "created_at", "desc"
        if column not in SORTABLE:
            column = "created_at"
        direction = "asc" if direction.lower() == "asc" else "desc"

        where = ["1=1"]
        params: list[Any] = []
        if not include_deleted:
            where.append("a.deleted_at IS NULL")
        if kind:
            where.append("a.kind = ?")
            params.append(kind)
        if model_id:
            where.append("a.model_id = ?")
            params.append(model_id)
        if seed is not None:
            where.append("a.seed = ?")
            params.append(seed)
        if q:
            # Free-text search covers the prompt *and* the tags, so "Red" finds
            # an asset tagged "Redhead".
            match = _fts_query(q) if self.fts else None
            tag_like = f"%{q}%"
            if match:
                where.append(
                    "(a.rowid IN (SELECT rowid FROM assets_fts "
                    "WHERE assets_fts MATCH ?) "
                    "OR EXISTS (SELECT 1 FROM tags t "
                    "WHERE t.asset_id=a.id AND t.tag LIKE ?))")
                params.extend([match, tag_like])
            else:
                where.append(
                    "(a.prompt LIKE ? OR EXISTS (SELECT 1 FROM tags t "
                    "WHERE t.asset_id=a.id AND t.tag LIKE ?))")
                params.extend([f"%{q}%", tag_like])
        if tag:
            where.append("EXISTS (SELECT 1 FROM tags t "
                         "WHERE t.asset_id=a.id AND t.tag LIKE ?)")
            params.append(f"%{tag}%")

        if cursor:
            try:
                value, cid = _decode_cursor(cursor)
                op = "<" if direction == "desc" else ">"
                where.append(
                    f"(a.{column} {op} ? OR (a.{column} = ? AND a.id {op} ?))")
                params.extend([value, value, cid])
            except Exception:
                pass  # ignore a malformed cursor rather than 500

        limit = max(1, min(int(limit), 200))
        sql = (
            "SELECT a.* FROM assets a WHERE " + " AND ".join(where)
            + f" ORDER BY a.{column} {direction}, a.id {direction} LIMIT ?")
        params.append(limit + 1)
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        has_more = len(rows) > limit
        rows = rows[:limit]
        records = [self._to_dict(r) for r in rows]
        next_cursor = None
        if has_more and records:
            last = rows[-1]
            next_cursor = _encode_cursor(last[column], last["id"])
        return records, next_cursor

    def deleted_assets(self) -> list[dict]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM assets WHERE deleted_at IS NOT NULL").fetchall()
        return [self._to_dict(r) for r in rows]

    def distinct_tags(self, q: Optional[str] = None, limit: int = 200) -> list[str]:
        sql = "SELECT DISTINCT tag FROM tags"
        params: list[Any] = []
        if q:
            sql += " WHERE tag LIKE ?"
            params.append(f"%{q}%")
        sql += " ORDER BY tag LIMIT ?"
        params.append(max(1, min(int(limit), 1000)))
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
        return [r["tag"] for r in rows]

    def expired(self, cutoff_iso: str) -> list[dict]:
        """Live, unpinned assets created before ``cutoff_iso``."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM assets WHERE deleted_at IS NULL AND pinned=0 "
                "AND created_at < ?", (cutoff_iso,)).fetchall()
        return [self._to_dict(r) for r in rows]

    def stats(self) -> dict:
        with self._lock:
            row = self._conn.execute(
                "SELECT COUNT(*) AS n, COALESCE(SUM(bytes),0) AS b "
                "FROM assets WHERE deleted_at IS NULL").fetchone()
            kinds = self._conn.execute(
                "SELECT kind, COUNT(*) AS n FROM assets "
                "WHERE deleted_at IS NULL GROUP BY kind").fetchall()
        return {
            "count": row["n"],
            "bytes": row["b"],
            "kinds": {k["kind"]: k["n"] for k in kinds},
        }

    def all_records(self) -> Iterable[dict]:
        with self._lock:
            rows = self._conn.execute("SELECT * FROM assets").fetchall()
        return [self._to_dict(r) for r in rows]