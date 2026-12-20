"""Persistence: JSON file store and SQLite store for run reports."""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import List, Optional, Union

from .errors import NotFoundError, StorageError
from .models import RunReport

PathLike = Union[str, Path]


class JsonStore:
    """One JSON file per run inside a directory."""

    def __init__(self, directory: PathLike):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)

    def _path(self, run_id: str) -> Path:
        safe = "".join(c for c in run_id if c.isalnum() or c in "-_")
        return self.directory / f"{safe}.json"

    def save(self, report: RunReport) -> Path:
        path = self._path(report.run_id)
        try:
            path.write_text(json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
                            encoding="utf-8")
        except OSError as exc:
            raise StorageError(f"cannot save run: {exc}") from exc
        return path

    def load(self, run_id: str) -> RunReport:
        path = self._path(run_id)
        if not path.exists():
            raise NotFoundError(f"run not found: {run_id}")
        try:
            return RunReport.from_dict(json.loads(path.read_text(encoding="utf-8")))
        except (OSError, json.JSONDecodeError, KeyError) as exc:
            raise StorageError(f"cannot load run {run_id}: {exc}") from exc

    def list_runs(self) -> List[str]:
        return sorted(p.stem for p in self.directory.glob("*.json"))

    def delete(self, run_id: str) -> bool:
        path = self._path(run_id)
        if path.exists():
            path.unlink()
            return True
        return False


class SqliteStore:
    """SQLite-backed store with indexed model/suite/mean columns for queries."""

    def __init__(self, path: PathLike):
        self.path = str(path)
        try:
            self._conn = sqlite3.connect(self.path)
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    model TEXT NOT NULL,
                    suite TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    n INTEGER NOT NULL,
                    mean_primary REAL NOT NULL,
                    payload TEXT NOT NULL
                )
                """
            )
            self._conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_runs_model ON runs(model)")
            self._conn.commit()
        except sqlite3.Error as exc:
            raise StorageError(f"cannot open sqlite store: {exc}") from exc

    def save(self, report: RunReport) -> str:
        try:
            self._conn.execute(
                "INSERT OR REPLACE INTO runs VALUES (?, ?, ?, ?, ?, ?, ?)",
                (report.run_id, report.model, report.suite, report.created_at,
                 report.n, report.mean_primary,
                 json.dumps(report.to_dict(), ensure_ascii=False)),
            )
            self._conn.commit()
        except sqlite3.Error as exc:
            raise StorageError(f"cannot save run: {exc}") from exc
        return report.run_id

    def load(self, run_id: str) -> RunReport:
        row = self._conn.execute(
            "SELECT payload FROM runs WHERE run_id = ?", (run_id,)).fetchone()
        if row is None:
            raise NotFoundError(f"run not found: {run_id}")
        return RunReport.from_dict(json.loads(row[0]))

    def list_runs(self, model: Optional[str] = None) -> List[dict]:
        if model:
            rows = self._conn.execute(
                "SELECT run_id, model, suite, created_at, n, mean_primary "
                "FROM runs WHERE model = ? ORDER BY created_at", (model,)).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT run_id, model, suite, created_at, n, mean_primary "
                "FROM runs ORDER BY created_at").fetchall()
        keys = ["run_id", "model", "suite", "created_at", "n", "mean_primary"]
        return [dict(zip(keys, row)) for row in rows]

    def best_run(self, suite: Optional[str] = None) -> Optional[dict]:
        runs = self.list_runs()
        if suite:
            runs = [r for r in runs if r["suite"] == suite]
        return max(runs, key=lambda r: r["mean_primary"]) if runs else None

    def delete(self, run_id: str) -> bool:
        cursor = self._conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
        self._conn.commit()
        return cursor.rowcount > 0

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "SqliteStore":
        return self

    def __exit__(self, *exc) -> bool:
        self.close()
        return False
