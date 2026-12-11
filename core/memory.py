"""Memory stream в духе Generative Agents (arXiv:2304.03442).

Записи (текст, тип, timestamp, importance 1-10) хранятся в SQLite.
Ретрив — взвешенная сумма recency / importance / relevance, где
relevance — лексическое совпадение слов без внешних embedding-сервисов.
Периодическая рефлексия агрегирует свежие записи через LLM либо
офлайн-эвристикой и сохраняется отдельной записью типа "reflection".
"""

from __future__ import annotations

import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

from .text import content_words, lexical_overlap

_SCHEMA = """
CREATE TABLE IF NOT EXISTS memory (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    text TEXT NOT NULL,
    type TEXT NOT NULL DEFAULT 'observation',
    ts REAL NOT NULL,
    importance INTEGER NOT NULL DEFAULT 5,
    pinned INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_memory_ts ON memory(ts);
"""


@dataclass
class MemoryRecord:
    id: int
    text: str
    type: str
    ts: float
    importance: int
    pinned: bool = False

    @property
    def age_hours(self) -> float:
        return max(0.0, (time.time() - self.ts) / 3600.0)


class MemoryStream:
    """Поток воспоминаний с ретривом по recency/importance/relevance."""

    def __init__(
        self,
        db_path: str | Path,
        *,
        recency_half_life_hours: float = 24.0,
        w_recency: float = 1.0,
        w_importance: float = 1.0,
        w_relevance: float = 2.0,
    ) -> None:
        self.db_path = str(db_path)
        Path(self.db_path).parent.mkdir(parents=True, exist_ok=True) \
            if self.db_path != ":memory:" else None
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        try:  # миграция для баз, созданных до появления pinned
            self._conn.execute(
                "ALTER TABLE memory ADD COLUMN pinned INTEGER NOT NULL DEFAULT 0")
            self._conn.commit()
        except sqlite3.OperationalError:
            pass
        self.half_life = recency_half_life_hours
        self.w_recency = w_recency
        self.w_importance = w_importance
        self.w_relevance = w_relevance

    def close(self) -> None:
        self._conn.close()

    # ------------------------------------------------------------------
    # Запись
    # ------------------------------------------------------------------

    def add(
        self,
        text: str,
        *,
        type: str = "observation",
        importance: int = 5,
        ts: float | None = None,
    ) -> int:
        importance = max(1, min(10, int(importance)))
        cur = self._conn.execute(
            "INSERT INTO memory(text, type, ts, importance) VALUES (?,?,?,?)",
            (text, type, ts if ts is not None else time.time(), importance),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def pin(self, rec_id: int, on: bool = True) -> bool:
        """«Помнить всегда»: pinned-запись получает importance=10 и всегда
        попадает в контекст ретрива."""
        cur = self._conn.execute(
            "UPDATE memory SET pinned=?, importance=MAX(importance, ?) "
            "WHERE id=?", (int(on), 10 if on else 1, rec_id))
        self._conn.commit()
        return cur.rowcount > 0

    # ------------------------------------------------------------------
    # Чтение
    # ------------------------------------------------------------------

    def all(self, limit: int = 500, offset: int = 0) -> list[MemoryRecord]:
        rows = self._conn.execute(
            "SELECT * FROM memory ORDER BY ts DESC LIMIT ? OFFSET ?",
            (limit, offset),
        ).fetchall()
        return [self._to_record(r) for r in rows]

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM memory").fetchone()[0])

    def pinned_all(self) -> list[MemoryRecord]:
        """Все закреплённые записи (для принудительного включения в контекст)."""
        rows = self._conn.execute(
            "SELECT * FROM memory WHERE pinned=1 ORDER BY ts DESC").fetchall()
        return [self._to_record(r) for r in rows]

    def window(self, start_ts: float, end_ts: float,
               limit: int = 500) -> list[MemoryRecord]:
        """Записи в интервале времени (хронологически) — для дневника."""
        rows = self._conn.execute(
            "SELECT * FROM memory WHERE ts >= ? AND ts < ? "
            "ORDER BY ts LIMIT ?", (start_ts, end_ts, limit)).fetchall()
        return [self._to_record(r) for r in rows]

    def last(self, n: int = 20) -> list[MemoryRecord]:
        rows = self._conn.execute(
            "SELECT * FROM memory ORDER BY ts DESC LIMIT ?", (n,)
        ).fetchall()
        return [self._to_record(r) for r in reversed(rows)]

    def since_last_reflection(self) -> list[MemoryRecord]:
        """Записи после последней рефлексии (хронологически)."""
        row = self._conn.execute(
            "SELECT MAX(ts) FROM memory WHERE type='reflection'"
        ).fetchone()
        last_ref = row[0] or 0.0
        rows = self._conn.execute(
            "SELECT * FROM memory WHERE ts > ? ORDER BY ts", (last_ref,)
        ).fetchall()
        return [self._to_record(r) for r in rows]

    # ------------------------------------------------------------------
    # Ретрив
    # ------------------------------------------------------------------

    def retrieve(
        self,
        query: str,
        *,
        k: int = 5,
        now: float | None = None,
        candidate_limit: int = 200,
    ) -> list[MemoryRecord]:
        """Top-k записей по взвешенной сумме recency+importance+relevance.

        Закреплённые («помнить всегда») записи идут первыми и не вытесняются
        очками — они всегда попадают в контекст.
        """
        now = time.time() if now is None else now
        qwords = content_words(query)
        candidates = self.all(limit=candidate_limit)
        pinned = [r for r in candidates if r.pinned]
        pinned_ids = {r.id for r in pinned}

        def score(r: MemoryRecord) -> float:
            age_h = max(0.0, (now - r.ts) / 3600.0)
            recency = math.pow(0.5, age_h / self.half_life)
            importance = r.importance / 10.0
            relevance = lexical_overlap(qwords, r.text)
            return (self.w_recency * recency
                    + self.w_importance * importance
                    + self.w_relevance * relevance)

        rest = sorted((r for r in candidates if r.id not in pinned_ids),
                      key=score, reverse=True)[:k]
        return pinned + rest

    # ------------------------------------------------------------------
    # Рефлексия
    # ------------------------------------------------------------------

    async def reflect(self, llm=None, *, window: int = 30) -> MemoryRecord | None:
        """Обобщает записи с последней рефлексии и сохраняет вывод.

        С LLM — через chat-вызов, без него — офлайн-эвристика
        (частотные темы + самые важные записи).
        """
        recent = self.since_last_reflection()[-window:]
        if not recent:
            return None
        digest = "\n".join(f"- [{r.type}] {r.text}" for r in recent)
        if llm is not None and not getattr(llm, "offline", True):
            resp = await llm.chat([
                {"role": "system", "content":
                 "Ты модуль рефлексии. Обобщи записи памяти в 2-3 вывода "
                 "о собеседнике и ходе общения. Пиши кратко, по-русски."},
                {"role": "user", "content": digest},
            ], temperature=0.3, max_tokens=300)
            text = resp.content.strip()
        else:
            topics = self._top_topics(recent)
            important = sorted(recent, key=lambda r: r.importance,
                               reverse=True)[:3]
            bits = []
            if topics:
                bits.append("Частые темы: " + ", ".join(topics))
            if important:
                bits.append("Важное: " + "; ".join(r.text[:80] for r in important))
            text = ". ".join(bits) or "Пока мало материала для выводов."
        rid = self.add(text, type="reflection", importance=8)
        return MemoryRecord(rid, text, "reflection", time.time(), 8)

    @staticmethod
    def _top_topics(records: list[MemoryRecord], top: int = 5) -> list[str]:
        freq: dict[str, int] = {}
        for r in records:
            if r.type == "reflection":
                continue
            for w in content_words(r.text):
                freq[w] = freq.get(w, 0) + 1
        return sorted(freq, key=lambda w: freq[w], reverse=True)[:top]

    def clear(self) -> None:
        self._conn.execute("DELETE FROM memory")
        self._conn.commit()

    @staticmethod
    def _to_record(row: sqlite3.Row) -> MemoryRecord:
        return MemoryRecord(
            id=row["id"], text=row["text"], type=row["type"],
            ts=row["ts"], importance=row["importance"],
            pinned=bool(row["pinned"]),
        )
