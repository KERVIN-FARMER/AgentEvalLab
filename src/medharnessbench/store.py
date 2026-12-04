"""SQLite-backed storage for per-patient MIMIC-IV CSV extracts.

This module loads ``subset_*/<subject_id>/{hosp,icu}/*.csv`` files into a
shared SQLite database on first access and exposes a single query entry
point, so service code never touches CSV files directly.
"""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path
from typing import Any

import pandas as pd


class PatientStore:
    """Lazy per-patient CSV loader backed by one shared SQLite database.

    Rows from every loaded patient coexist in the same tables (MIMIC-IV CSVs
    already carry ``subject_id`` on every row), so any number of subjects can
    be queried through one store.

    Attributes:
        data_dir: Root directory containing one ``<subject_id>/`` folder per
            patient, each with ``hosp/`` and/or ``icu/`` CSV files.
    """

    def __init__(self, data_dir: str | Path, db_path: str | Path = ":memory:") -> None:
        """Initialize the store without loading any patient data.

        Args:
            data_dir: Directory whose immediate subdirectories are MIMIC-IV
                ``subject_id`` folders.
            db_path: SQLite database path. Defaults to an in-memory database;
                pass a file path to cache imports across process restarts.

        Raises:
            FileNotFoundError: If ``data_dir`` does not exist.
        """
        self.data_dir = Path(data_dir)
        if not self.data_dir.is_dir():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._loaded: set[str] = set()
        self._known_tables: set[str] = set()
        if db_path != ":memory:":
            self._recover_loaded_state()

    def _recover_loaded_state(self) -> None:
        """Rebuild per-subject load state when reopening a file-backed database."""
        tables = {
            row[0]
            for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            )
        }
        self._known_tables = tables
        subjects: set[str] = set()
        for table in tables:
            columns = {
                row[1] for row in self._conn.execute(f'PRAGMA table_info("{table}")')
            }
            if "subject_id" not in columns:
                continue
            rows = self._conn.execute(
                f'SELECT DISTINCT subject_id FROM "{table}"'
            ).fetchall()
            subjects.update(str(row[0]) for row in rows)
        self._loaded = subjects

    def list_subjects(self) -> list[str]:
        """List subject_ids available under ``data_dir``.

        Returns:
            Sorted list of subject_id strings (directory names).
        """
        return sorted(
            p.name for p in self.data_dir.iterdir() if p.is_dir() and p.name.isdigit()
        )

    def ensure_loaded(self, subject_id: str) -> None:
        """Import every CSV for one patient into SQLite (idempotent).

        Args:
            subject_id: MIMIC-IV subject identifier; must name a directory
                directly under ``data_dir``.

        Raises:
            KeyError: If no directory exists for ``subject_id``.
        """
        if subject_id in self._loaded:
            return
        subject_dir = self.data_dir / subject_id
        if not subject_dir.is_dir():
            raise KeyError(f"Unknown subject_id: {subject_id}")
        with self._lock:
            if subject_id in self._loaded:
                return
            for csv_path in sorted(subject_dir.glob("*/*.csv")):
                table = csv_path.stem
                # ICD codes keep leading zeros and mix digits/letters — force str.
                frame = pd.read_csv(csv_path, dtype={"icd_code": "string"})
                frame.to_sql(table, self._conn, if_exists="append", index=False)
                self._known_tables.add(table)
            self._loaded.add(subject_id)

    def ensure_dict_loaded(self, dict_dir: str | Path) -> None:
        """Import dictionary CSVs (d_items, d_labitems) into SQLite.

        Args:
            dict_dir: Directory containing ``d_items.csv`` and
                ``d_labitems.csv`` (MIMIC-IV ``_dict`` folder).

        Raises:
            FileNotFoundError: If ``dict_dir`` or a dictionary CSV is missing.
        """
        dict_dir = Path(dict_dir)
        if not dict_dir.is_dir():
            raise FileNotFoundError(f"Dictionary directory not found: {dict_dir}")
        with self._lock:
            for table in ("d_items", "d_labitems"):
                if table in self._known_tables:
                    continue
                csv_path = dict_dir / f"{table}.csv"
                if not csv_path.is_file():
                    raise FileNotFoundError(f"Dictionary CSV not found: {csv_path}")
                frame = pd.read_csv(csv_path)
                frame.to_sql(table, self._conn, if_exists="append", index=False)
                self._known_tables.add(table)

    def query(self, sql: str, params: tuple[Any, ...] = ()) -> list[dict[str, Any]]:
        """Run a SQL query and return rows as plain dicts.

        Args:
            sql: SQL statement with optional ``?`` placeholders.
            params: Values bound to the placeholders.

        Returns:
            List of rows, each a dict keyed by column name. Values that are
            NULL in SQLite come back as ``None``.
        """
        with self._lock:
            cursor = self._conn.execute(sql, params)
            return [dict(row) for row in cursor.fetchall()]

    @property
    def loaded_subjects(self) -> set[str]:
        """Subject_ids whose CSVs have been imported into SQLite."""
        return set(self._loaded)

    def close(self) -> None:
        """Close the underlying SQLite connection."""
        self._conn.close()
