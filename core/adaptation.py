"""Именованные параметры адаптации с журналом изменений (SQLite).

Требование задания: показать, какие данные изменили поведение системы.
Для каждого параметра хранятся начальное и текущее значение и границы;
каждое изменение пишется в журнал (сигнал, старое → новое значение).
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

_SCHEMA = """
CREATE TABLE IF NOT EXISTS adaptation_params (
    name TEXT PRIMARY KEY,
    value REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS adaptation_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS adaptation_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,
    name TEXT NOT NULL,
    old_value REAL,
    new_value REAL NOT NULL,
    signal TEXT NOT NULL
);
"""


@dataclass
class AdaptationEntry:
    ts: float
    name: str
    old_value: float | None
    new_value: float
    signal: str


class AdaptationStore:
    """Хранилище весов адаптации: defaults → текущие значения + журнал."""

    def __init__(
        self,
        db_path: str | Path,
        defaults: dict[str, float],
        bounds: dict[str, tuple[float, float]] | None = None,
    ) -> None:
        self.db_path = str(db_path)
        if self.db_path != ":memory:":
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self.defaults = dict(defaults)
        self.bounds = bounds or {}
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._seed()

    def close(self) -> None:
        self._conn.close()

    def _seed(self) -> None:
        """При первом запуске фиксирует начальные значения."""
        stored = self._conn.execute(
            "SELECT value FROM adaptation_meta WHERE key='defaults'"
        ).fetchone()
        if stored is None:
            self._conn.execute(
                "INSERT INTO adaptation_meta(key, value) VALUES ('defaults', ?)",
                (json.dumps(self.defaults),)
            )
            for name, value in self.defaults.items():
                self._conn.execute(
                    "INSERT OR IGNORE INTO adaptation_params(name, value) "
                    "VALUES (?, ?)", (name, value)
                )
            self._conn.commit()
        else:
            # Параметры, появившиеся в defaults после первого запуска.
            for name, value in self.defaults.items():
                cur = self._conn.execute(
                    "INSERT OR IGNORE INTO adaptation_params(name, value) "
                    "VALUES (?, ?)", (name, value)
                )
            self._conn.commit()

    # ------------------------------------------------------------------
    # Чтение
    # ------------------------------------------------------------------

    def get(self, name: str, default: float | None = None) -> float:
        row = self._conn.execute(
            "SELECT value FROM adaptation_params WHERE name=?", (name,)
        ).fetchone()
        if row is None:
            if default is not None:
                return default
            raise KeyError(f"Неизвестный параметр адаптации: {name}")
        return float(row["value"])

    def get_all(self) -> dict[str, float]:
        rows = self._conn.execute(
            "SELECT name, value FROM adaptation_params ORDER BY name"
        ).fetchall()
        return {r["name"]: float(r["value"]) for r in rows}

    def initial(self) -> dict[str, float]:
        """Начальные значения, зафиксированные при первом запуске."""
        row = self._conn.execute(
            "SELECT value FROM adaptation_meta WHERE key='defaults'"
        ).fetchone()
        return json.loads(row["value"]) if row else dict(self.defaults)

    # ------------------------------------------------------------------
    # Изменение
    # ------------------------------------------------------------------

    def set(self, name: str, value: float, *, signal: str = "manual",
            log: bool = True) -> float:
        row = self._conn.execute(
            "SELECT value FROM adaptation_params WHERE name=?", (name,)
        ).fetchone()
        old = float(row["value"]) if row else None
        value = self._clamp(name, float(value))
        self._conn.execute(
            "INSERT INTO adaptation_params(name, value) VALUES (?, ?) "
            "ON CONFLICT(name) DO UPDATE SET value=excluded.value",
            (name, value),
        )
        if log:
            self._conn.execute(
                "INSERT INTO adaptation_log(ts, name, old_value, new_value, "
                "signal) VALUES (?,?,?,?,?)",
                (time.time(), name, old, value, signal),
            )
        self._conn.commit()
        return value

    def adjust(self, name: str, delta: float, *, signal: str) -> float:
        """Инкрементное изменение с записью сигнала в журнал."""
        return self.set(name, self.get(name) + delta, signal=signal)

    def reset(self, *, signal: str = "reset") -> None:
        """Сброс всех параметров к начальным значениям."""
        for name, value in self.initial().items():
            old = self.get(name, None)
            self._conn.execute(
                "INSERT INTO adaptation_params(name, value) VALUES (?, ?) "
                "ON CONFLICT(name) DO UPDATE SET value=excluded.value",
                (name, value),
            )
            self._conn.execute(
                "INSERT INTO adaptation_log(ts, name, old_value, new_value, "
                "signal) VALUES (?,?,?,?,?)",
                (time.time(), name, old, value, signal),
            )
        self._conn.commit()

    def journal(self, limit: int = 200) -> list[AdaptationEntry]:
        rows = self._conn.execute(
            "SELECT ts, name, old_value, new_value, signal "
            "FROM adaptation_log ORDER BY id DESC LIMIT ?", (limit,)
        ).fetchall()
        return [AdaptationEntry(r["ts"], r["name"], r["old_value"],
                                r["new_value"], r["signal"]) for r in rows]

    def _clamp(self, name: str, value: float) -> float:
        lo, hi = self.bounds.get(name, (0.0, 1.0) if name in self.defaults
                                 else (float("-inf"), float("inf")))
        return max(lo, min(hi, value))
