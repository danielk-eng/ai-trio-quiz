"""Движок «Фабрики опросников»: тренды → фактура → генерация → прохождение.

Ядро: core.llm (генерация вопросов), core.adaptation (уровень сложности,
веса типов вопросов, интерес к темам + журнал сигналов), core.memory
(заметки о действиях пользователя).
"""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
import time
from datetime import date
from pathlib import Path
from typing import Any

from core.adaptation import AdaptationStore
from core.llm import LLMClient, LLMError, LLMSettings
from core.memory import MemoryStream

from . import profile as PROF
from . import questions as Q
from . import wiki
from .config import (ARTICLE_TTL_SEC, BLITZ_GRACE_SEC, BLITZ_SECONDS,
                     DAILY_PER_TOPIC, DAILY_TOPICS, LLM_MAX_TOKENS,
                     PERSONAL_TOPICS_SHOW, QUIZ_Q_MAX, QUIZ_Q_MIN,
                     SM2_FIRST_DAYS, SM2_LAPSE_SEC, SM2_SECOND_DAYS,
                     TREND_TTL_SEC, WIKI_SEARCH_MAX_INTERESTS,
                     WIKI_SEARCH_PER_INTEREST)

DATA_DIR = Path(__file__).parent / "data"

# Параметры адаптации:
# - difficulty_level 0..1 → число вопросов (5..8) и целевая сложность;
# - qtype:<тип> — вес типа вопроса: растёт при ошибках (нужна практика);
# - topic:<тема> — интерес к теме (динамический параметр, старт 0.5).
ADAPTATION_DEFAULTS: dict[str, float] = {
    "difficulty_level": 0.5,
    **{f"qtype:{t}": 1.0 for t in Q.QUESTION_TYPES},
}
ADAPTATION_BOUNDS: dict[str, tuple[float, float]] = {
    "difficulty_level": (0.1, 0.95),
    **{f"qtype:{t}": (0.2, 3.0) for t in Q.QUESTION_TYPES},
}
TOPIC_DEFAULT, TOPIC_MIN, TOPIC_MAX = 0.5, 0.0, 1.0

# Пресеты «набора из 5 опросников» на одну тему: разные фокусы и
# типы вопросов. qtypes=None — без ограничения (смешанный набор).
QUIZ_PRESETS: tuple[dict[str, Any], ...] = (
    {"key": "facts", "label": "Факты и даты",
     "qtypes": ("факт", "дата", "число"), "diff": -0.3,
     "note": "даты, числа и факты из текста статьи"},
    {"key": "truth", "label": "Правда или ложь",
     "qtypes": ("верно/неверно",), "diff": 0.0,
     "note": "проверка утверждений из статьи"},
    {"key": "terms", "label": "Термины и понятия",
     "qtypes": ("термин", "персона", "место"), "diff": 0.2,
     "note": "имена, места и понятия статьи"},
    {"key": "chrono", "label": "Хронология",
     "qtypes": ("дата", "число"), "diff": 0.1,
     "note": "события и величины в датах и числах"},
    {"key": "expert", "label": "Сложный уровень",
     "qtypes": None, "diff": 0.6,
     "note": "самые фактоёмкие и сложные вопросы"},
)
QUIZ_PRESET_LABELS = {p["key"]: p["label"] for p in QUIZ_PRESETS}
QUIZ_STATUSES = ("draft", "in_review", "ready")
QUIZ_STATUS_LABELS = {"draft": "черновик", "in_review": "на проверке",
                      "ready": "готов к публикации"}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS trend_cache (
    article TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    views INTEGER NOT NULL DEFAULT 0,
    rank INTEGER NOT NULL DEFAULT 0,
    demo INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS article_cache (
    article TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    summary TEXT,
    text TEXT NOT NULL,
    url TEXT,
    thumbnail TEXT,
    fetched_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS quizzes (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    topic TEXT NOT NULL,
    article TEXT NOT NULL,
    title TEXT NOT NULL,
    url TEXT,
    generator TEXT NOT NULL,
    difficulty REAL NOT NULL,
    questions TEXT NOT NULL,
    kind TEXT NOT NULL DEFAULT 'topic',
    day_key TEXT,
    thumbnail TEXT,
    mode TEXT NOT NULL DEFAULT 'normal',
    created_ts REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    quiz_id INTEGER NOT NULL,
    finished_ts REAL NOT NULL,
    score INTEGER NOT NULL,
    total INTEGER NOT NULL,
    detail TEXT NOT NULL,
    points INTEGER NOT NULL DEFAULT 0,
    best_combo INTEGER NOT NULL DEFAULT 0,
    mode TEXT NOT NULL DEFAULT 'normal'
);
CREATE TABLE IF NOT EXISTS review_cards (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    qkey TEXT UNIQUE NOT NULL,
    quiz_id INTEGER,
    question TEXT NOT NULL,
    ef REAL NOT NULL DEFAULT 2.5,
    reps INTEGER NOT NULL DEFAULT 0,
    lapses INTEGER NOT NULL DEFAULT 0,
    interval_days REAL NOT NULL DEFAULT 0,
    due_ts REAL NOT NULL,
    created_ts REAL NOT NULL,
    last_ts REAL
);
CREATE TABLE IF NOT EXISTS question_marks (
    quiz_id INTEGER NOT NULL,
    q_index INTEGER NOT NULL,
    rating INTEGER,
    flagged INTEGER NOT NULL DEFAULT 0,
    ts REAL NOT NULL,
    PRIMARY KEY (quiz_id, q_index)
);
CREATE TABLE IF NOT EXISTS meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS preferences (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
"""

# Добавочные колонки для баз, созданных до расширения схемы.
_MIGRATIONS = (
    ("article_cache", "thumbnail", "TEXT"),
    ("quizzes", "kind", "TEXT NOT NULL DEFAULT 'topic'"),
    ("quizzes", "day_key", "TEXT"),
    ("quizzes", "thumbnail", "TEXT"),
    ("quizzes", "mode", "TEXT NOT NULL DEFAULT 'normal'"),
    ("attempts", "points", "INTEGER NOT NULL DEFAULT 0"),
    ("attempts", "best_combo", "INTEGER NOT NULL DEFAULT 0"),
    ("attempts", "mode", "TEXT NOT NULL DEFAULT 'normal'"),
    ("quizzes", "preset", "TEXT NOT NULL DEFAULT ''"),
    ("quizzes", "status", "TEXT NOT NULL DEFAULT 'draft'"),
)


def sm2_step(ef: float, reps: int, interval_days: float,
             quality: int) -> tuple[float, int, float]:
    """Один шаг SM-2: (ef, reps, interval) по качеству ответа 0..5.

    Лапс (quality < 3) сбрасывает серию и ставит короткую паузу —
    карточка возвращается в изучение почти сразу.
    """
    if quality >= 3:
        if reps == 0:
            interval_days = SM2_FIRST_DAYS
        elif reps == 1:
            interval_days = SM2_SECOND_DAYS
        else:
            interval_days = round(interval_days * ef)
        reps += 1
    else:
        reps = 0
        interval_days = SM2_LAPSE_SEC / 86400.0
    ef = max(1.3, ef + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02)))
    return ef, reps, interval_days


def score_quiz(
    questions: list[Q.Question],
    answers: list[str | None],
    *,
    times: list[float | None] | None = None,
    skips: set[int] | None = None,
    mode: str = "normal",
) -> dict[str, Any]:
    """Очки сессии: комбо-множитель серии верных и блиц-бонус за скорость.

    База 100 за верный ответ, множитель = длина текущей серии (до x5);
    ошибка сбрасывает серию, пропуск — нет. В блице верный ответ за
    пределами лимита не засчитывается, а быстрый даёт до +50 бонуса.
    """
    skips = skips or set()
    results, streak, best, points = [], 0, 0, 0
    for i, q in enumerate(questions):
        chosen = answers[i] if i < len(answers) else None
        skipped = i in skips
        elapsed = times[i] if times and i < len(times) else None
        ok = not skipped and Q.answer_correct(q, chosen)
        if ok and mode == "blitz" and elapsed is not None and \
                elapsed > BLITZ_SECONDS + BLITZ_GRACE_SEC:
            ok = False  # ответ верный, но лимит времени вышел
        pts = 0
        if ok:
            streak += 1
            best = max(best, streak)
            pts = 100 * min(streak, 5)
            if mode == "blitz" and elapsed is not None:
                pts += round(50 * max(0.0, 1.0 - elapsed / BLITZ_SECONDS))
        elif not skipped:
            streak = 0
        points += pts
        results.append({
            "i": i, "question": q.question, "chosen": chosen,
            "correct": ok, "skipped": skipped, "answer": q.answer,
            "explanation": q.explanation, "qtype": q.qtype,
            "format": q.format, "points": pts,
        })
    return {"results": results, "points": points, "best_combo": best,
            "score": sum(r["correct"] for r in results),
            "answered": len(questions) - len(skips & set(range(len(questions))))}


def topic_key(topic: str) -> str:
    """Имя параметра интереса для темы (динамический параметр).

    URL-ключи статей («Сталин,_Иосиф») и отображаемые названия
    («Сталин, Иосиф») приводятся к одной форме — иначе одна тема
    получает два параметра интереса.
    """
    slug = re.sub(r"[_\s]+", " ", topic.strip().lower())[:40]
    return f"topic:{slug}"


class QuizEngine:
    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        llm: LLMClient | None = None,
    ) -> None:
        self.data_dir = Path(data_dir) if data_dir else DATA_DIR
        self.data_dir.mkdir(parents=True, exist_ok=True)
        db = str(self.data_dir / "quiz.db")
        self.llm = llm or LLMClient(LLMSettings.from_env())
        self.memory = MemoryStream(db)
        self.adaptation = AdaptationStore(db, ADAPTATION_DEFAULTS,
                                        ADAPTATION_BOUNDS)
        self._conn = sqlite3.connect(db, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._migrate()

    def _migrate(self) -> None:
        for table, col, decl in _MIGRATIONS:
            cols = {r[1] for r in self._conn.execute(
                f"PRAGMA table_info({table})")}
            if col not in cols:
                self._conn.execute(
                    f"ALTER TABLE {table} ADD COLUMN {col} {decl}")
        # Старые ключи «topic:X,_Y» (URL-формы) слить в канонические.
        if not self._meta_get("topic_keys_migrated"):
            rows = self._conn.execute(
                "SELECT name, value FROM adaptation_params "
                "WHERE name LIKE 'topic:%'").fetchall()
            for r in rows:
                canon = topic_key(r["name"][len("topic:"):])
                if canon == r["name"]:
                    continue
                cur = self._conn.execute(
                    "SELECT value FROM adaptation_params WHERE name=?",
                    (canon,)).fetchone()
                if cur is None:
                    self._conn.execute(
                        "UPDATE adaptation_params SET name=? WHERE name=?",
                        (canon, r["name"]))
                else:  # оставить значение, дальше всего ушедшее от 0.5
                    keep = r["value"] if abs(r["value"] - 0.5) > \
                        abs(cur["value"] - 0.5) else cur["value"]
                    self._conn.execute(
                        "UPDATE adaptation_params SET value=? WHERE name=?",
                        (keep, canon))
                    self._conn.execute(
                        "DELETE FROM adaptation_params WHERE name=?",
                        (r["name"],))
            self._meta_set("topic_keys_migrated", "1")
        self._conn.commit()

    # ------------------------------------------------------------------
    # meta
    # ------------------------------------------------------------------

    def _meta_get(self, key: str) -> str | None:
        row = self._conn.execute(
            "SELECT value FROM meta WHERE key=?", (key,)).fetchone()
        return row["value"] if row else None

    def _meta_set(self, key: str, value: str) -> None:
        self._conn.execute(
            "INSERT INTO meta(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (key, value))
        self._conn.commit()

    # ------------------------------------------------------------------
    # Профиль читателя (анкета: интересы + возрастной диапазон)
    # ------------------------------------------------------------------

    PROFILE_KEY = "reader_profile"

    def get_profile(self) -> dict[str, Any]:
        """Профиль читателя; битая запись трактуется как пустая."""
        row = self._conn.execute(
            "SELECT value FROM preferences WHERE key=?",
            (self.PROFILE_KEY,)).fetchone()
        if row is None:
            return PROF.default_profile()
        try:
            return PROF.validate_profile(json.loads(row["value"]))
        except (ValueError, json.JSONDecodeError):
            return PROF.default_profile()

    def profile_view(self) -> dict[str, Any]:
        """Профиль для API/UI: данные, полоса возраста, пресеты."""
        prof = self.get_profile()
        band = PROF.age_band(prof)
        age = PROF.effective_age(prof)
        lo, hi = prof["age_min"], prof["age_max"]
        return {
            "profile": prof,
            "interests": prof["interests"],
            "age_min": lo, "age_max": hi,
            "age_label": (f"{lo}–{hi}" if lo is not None and hi is not None
                          else str(lo or hi) if age is not None else ""),
            "band": band,
            "band_label": PROF.BANDS[band]["label"] if band else None,
            "band_note": PROF.BANDS[band]["note"] if band else None,
            "presets": [p["label"] for p in PROF.INTEREST_PRESETS],
        }

    def save_profile(self, data: dict[str, Any]) -> dict[str, Any]:
        """Сохраняет анкету; при смене возрастной полосы — сигнал
        age_band в журнал адаптации и небольшая корректировка
        целевой сложности."""
        prof = PROF.validate_profile(data)
        old = self.get_profile()
        old_band = PROF.age_band(old)
        band = PROF.age_band(prof)
        self._conn.execute(
            "INSERT INTO preferences(key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
            (self.PROFILE_KEY, json.dumps(prof, ensure_ascii=False)))
        self._conn.commit()
        if band != old_band:
            age = PROF.effective_age(prof)
            if band:
                self.adaptation.set(
                    "age_band", round(age or 0, 1),
                    signal=(f"анкета читателя: возраст "
                            f"{prof['age_min']}–{prof['age_max']}, "
                            f"полоса «{PROF.BANDS[band]['label']}»"))
                nudge = PROF.BAND_DIFFICULTY_NUDGE.get(band, 0.0)
                if nudge:
                    self.adaptation.adjust(
                        "difficulty_level", nudge,
                        signal=f"подстройка сложности под полосу "
                               f"«{PROF.BANDS[band]['label']}»")
            elif old_band:
                self.adaptation.set(
                    "age_band", 0.0,
                    signal="анкета читателя: возраст убран")
        self.memory.add(
            f"[анкета] интересы: {', '.join(prof['interests']) or '—'}; "
            f"возраст: {prof['age_min']}–{prof['age_max'] or '—'}",
            type="profile", importance=4)
        return self.profile_view()

    def _validate_imported_profile(self, tables: dict[str, Any]) -> None:
        """Профиль в файле импорта должен проходить валидацию анкеты."""
        rows = tables.get("preferences")
        if not isinstance(rows, list):
            return
        for row in rows:
            if not isinstance(row, dict) or \
                    row.get("key") != self.PROFILE_KEY:
                continue
            try:
                PROF.validate_profile(json.loads(str(row.get("value"))))
            except (ValueError, json.JSONDecodeError) as e:
                raise ValueError(
                    f"некорректный профиль читателя в файле: {e}") from e

    # ------------------------------------------------------------------
    # Экспорт/импорт состояния (как в companion: весь слепок в JSON)
    # ------------------------------------------------------------------

    _STATE_TABLES = (
        "trend_cache", "article_cache", "quizzes", "attempts",
        "review_cards", "question_marks", "meta",
        "adaptation_params", "adaptation_meta", "adaptation_log",
        "preferences",
    )

    def export_state(self) -> dict[str, Any]:
        """Всё состояние приложения: построчный дамп таблиц в JSON."""
        tables: dict[str, list[dict]] = {}
        for t in self._STATE_TABLES:
            try:
                tables[t] = [dict(r) for r in self._conn.execute(
                    f"SELECT * FROM {t}")]
            except sqlite3.OperationalError:
                continue        # таблицы ещё нет — пропускаем
        return {"version": 1, "app": "quiz",
                "exported_at": time.time(), "tables": tables}

    def import_state(self, data: dict[str, Any]) -> dict[str, int]:
        """Восстановление из export_state(): таблицы перезаписываются."""
        if not isinstance(data, dict):
            raise ValueError("ожидается JSON-объект")
        if data.get("version") != 1 or data.get("app") != "quiz":
            raise ValueError("это не экспорт quiz версии 1")
        tables = data.get("tables")
        if not isinstance(tables, dict):
            raise ValueError("нет раздела «tables»")
        self._validate_imported_profile(tables)
        counts: dict[str, int] = {}
        with self._conn:
            for t, rows in tables.items():
                if t not in self._STATE_TABLES or \
                        not isinstance(rows, list):
                    continue
                cols = [r[1] for r in self._conn.execute(
                    f"PRAGMA table_info({t})")]
                if not cols:
                    continue
                self._conn.execute(f"DELETE FROM {t}")
                ph = ",".join("?" * len(cols))
                n = 0
                for row in rows:
                    if not isinstance(row, dict):
                        continue
                    self._conn.execute(
                        f"INSERT INTO {t}({','.join(cols)}) "
                        f"VALUES ({ph})",
                        [row.get(c) for c in cols])
                    n += 1
                counts[t] = n
        return counts

    # ------------------------------------------------------------------
    # Темы: тренды Wikipedia + интерес пользователя
    # ------------------------------------------------------------------

    async def refresh_trends(self, force: bool = False) -> dict[str, Any]:
        """Обновляет кэш трендов mostviewed; при сбое — демо-набор."""
        fetched = float(self._meta_get("trend_fetched") or 0)
        if not force and time.time() - fetched < TREND_TTL_SEC \
                and self._meta_get("trend_day"):
            return {"skipped": True, "demo": self._meta_get("demo") == "1"}
        demo = False
        try:
            topics, day = await wiki.fetch_trending()
        except Exception as e:
            topics, day = wiki.load_demo_topics()
            demo = True
            self._meta_set("trend_error", str(e)[:200])
        self._conn.execute("DELETE FROM trend_cache")
        for t in topics:
            self._conn.execute(
                "INSERT INTO trend_cache(article, title, views, rank, demo) "
                "VALUES (?,?,?,?,?)",
                (t["article"], t["title"], t["views"], t["rank"], int(demo)))
        self._conn.commit()
        self._meta_set("trend_day", day)
        self._meta_set("trend_fetched", str(time.time()))
        self._meta_set("demo", "1" if demo else "0")
        return {"skipped": False, "demo": demo, "day": day,
                "topics": len(topics)}

    def _topic_interest(self, topic: str) -> float:
        return self.adaptation.get(topic_key(topic), TOPIC_DEFAULT)

    def _bump_topic(self, topic: str, delta: float, *, signal: str) -> float:
        name = topic_key(topic)
        new = max(TOPIC_MIN, min(TOPIC_MAX,
                                 self.adaptation.get(name, TOPIC_DEFAULT)
                                 + delta))
        self.adaptation.set(name, new, signal=signal)
        return new

    async def trending(self, force: bool = False) -> dict[str, Any]:
        """Предлагаемые темы, отсортированные по интересу пользователя."""
        await self.refresh_trends(force)
        rows = self._conn.execute(
            "SELECT * FROM trend_cache ORDER BY rank").fetchall()
        items = [{
            "article": r["article"], "title": r["title"],
            "views": r["views"], "rank": r["rank"],
            "interest": round(self._topic_interest(r["article"]), 3),
        } for r in rows]
        items.sort(key=lambda t: (-t["interest"], -t["views"]))
        return {"topics": items, "demo": self._meta_get("demo") == "1",
                "day": self._meta_get("trend_day") or "",
                "error": self._meta_get("trend_error")}

    # ------------------------------------------------------------------
    # «Подобрано для тебя»: темы по анкете читателя
    # ------------------------------------------------------------------

    async def personal_topics(self) -> dict[str, Any]:
        """Темы под заявленные интересы.

        Онлайн: Wikipedia opensearch по каждой рубрике, отфильтрованный
        по релевантности заголовка. Всегда: офлайн-пул с матчингом по
        ключевым словам. Без анкеты — пустой список.
        """
        prof = self.get_profile()
        interests = prof["interests"]
        base = {"interests": interests,
                "demo": self._meta_get("demo") == "1"}
        if not interests:
            return {**base, "topics": [], "reason": "no_interests"}
        found: list[dict[str, Any]] = []
        # --- онлайн-поиск по рубрикам ---
        queries = interests[:WIKI_SEARCH_MAX_INTERESTS]
        results = await asyncio.gather(
            *(wiki.search_titles(q, limit=WIKI_SEARCH_PER_INTEREST)
              for q in queries),
            return_exceptions=True)
        for interest, res in zip(queries, results):
            if not isinstance(res, list):
                continue
            kept = 0
            for r in res:
                if not PROF.title_relevant(interest, r["title"]):
                    continue
                found.append({
                    "article": r["article"], "title": r["title"],
                    "description": r.get("description", ""),
                    "matched": [interest], "source": "wiki",
                    # wiki-хиты уже отфильтрованы по релевантности —
                    # ставим выше очков пулового матчинга
                    "score": 100.0})
                kept += 1
                if kept >= 2:
                    break
        # --- офлайн-пул ---
        for m in PROF.match_pool(interests, limit=PERSONAL_TOPICS_SHOW * 2):
            found.append({**m, "source": "pool", "score": m["score"]})
        # дедупликация по каноническому ключу темы
        seen: set[str] = set()
        topics: list[dict[str, Any]] = []
        found.sort(key=lambda t: (-t["score"],
                                  0 if t["source"] == "wiki" else 1,
                                  t["title"]))
        for t in found:
            key = topic_key(t["article"])
            if key in seen:
                continue
            seen.add(key)
            topics.append({
                "article": t["article"], "title": t["title"],
                "matched": t["matched"], "source": t["source"],
                "description": t.get("description", ""),
            })
            if len(topics) >= PERSONAL_TOPICS_SHOW:
                break
        return {**base, "topics": topics}

    # ------------------------------------------------------------------
    # Фактура: статья Wikipedia с кэшем
    # ------------------------------------------------------------------

    async def _article(self, topic: str) -> wiki.WikiArticle:
        cached = self._conn.execute(
            "SELECT * FROM article_cache WHERE article=?", (topic,)).fetchone()
        if cached and time.time() - cached["fetched_at"] < ARTICLE_TTL_SEC:
            return wiki.WikiArticle(
                article=cached["article"], title=cached["title"],
                summary=cached["summary"] or "", text=cached["text"],
                url=cached["url"] or "",
                thumbnail=cached["thumbnail"] or "")
        art = await wiki.gather_article(topic)
        if not art.demo:  # демо-тексты в кэше не нужны — читаются из файла
            self._conn.execute(
                "INSERT INTO article_cache(article, title, summary, text, "
                "url, thumbnail, fetched_at) VALUES (?,?,?,?,?,?,?) "
                "ON CONFLICT(article) DO UPDATE SET title=excluded.title, "
                "summary=excluded.summary, text=excluded.text, "
                "url=excluded.url, thumbnail=excluded.thumbnail, "
                "fetched_at=excluded.fetched_at",
                (art.article, art.title, art.summary, art.text, art.url,
                 art.thumbnail, time.time()))
            self._conn.commit()
        return art

    # ------------------------------------------------------------------
    # Генерация викторины
    # ------------------------------------------------------------------

    def _quiz_size(self) -> tuple[int, float]:
        level = self.adaptation.get("difficulty_level")
        count = QUIZ_Q_MIN + round((QUIZ_Q_MAX - QUIZ_Q_MIN) * level)
        return count, 1.0 + 2.0 * level  # целевая сложность 1..3

    def _type_weights(self) -> dict[str, float]:
        return {t: self.adaptation.get(f"qtype:{t}", 1.0)
                for t in Q.QUESTION_TYPES}

    def _generation_params(self) -> tuple[int, float,
                                          dict[str, float], str]:
        """Параметры генерации с учётом анкеты читателя.

        Возрастной диапазон сдвигает целевую сложность и веса типов
        вопросов (см. profile.AGE_STYLES) и даёт LLM-инструкцию по
        аудитории. Возвращает (count, target, weights, age_note).
        """
        count, target = self._quiz_size()
        weights = self._type_weights()
        style = PROF.age_style_for(self.get_profile())
        if style:
            target = max(1.0, min(3.0,
                                  target + style["difficulty_shift"]))
            bias = style.get("type_bias") or {}
            weights = {t: weights[t] * bias.get(t, 1.0)
                       for t in weights}
        return count, target, weights, style.get("note", "")

    async def _gen_llm(self, title: str, text: str, count: int,
                       target: float,
                       weights: dict[str, float],
                       age_note: str = "") -> list[Q.Question] | None:
        """LLM-генерация с повторной попыткой при битом JSON.

        Работает и в офлайн-режиме: офлайн-движок core/llm.py отвечает
        на этот промпт валидным JSON той же схемы (генерация
        core/quizgen), так что конвейер идентичен с ключом и без.
        """
        label = "лёгких" if target < 1.7 else \
                "сложных" if target > 2.3 else "средних по сложности"
        hint = ", ".join(sorted(weights, key=weights.get,
                                reverse=True)[:3])
        for attempt in range(2):
            try:
                msgs = Q.build_llm_messages(title, text, count, label,
                                            hint, age_note=age_note)
                if attempt:
                    msgs.append({"role": "user", "content":
                                 "Ответ не распарсился. Пришли только "
                                 "JSON-массив, без текста и markdown."})
                resp = await self.llm.chat(
                    msgs, temperature=0.4, max_tokens=LLM_MAX_TOKENS)
                qs = Q.parse_llm_questions(resp.content)
                if len(qs) >= max(3, count - 2):
                    return qs
            except (LLMError, Q.QuestionParseError):
                continue
        return None

    async def _gen_for_article(
        self, art: wiki.WikiArticle, count: int, target: float,
        weights: dict[str, float], age_note: str = "",
    ) -> tuple[list[Q.Question], str]:
        """Вопросы по статье: LLM-путь, иначе офлайн-фолбэк."""
        llm_qs = await self._gen_llm(art.title, art.text, count,
                                     target, weights, age_note)
        if llm_qs:
            qs = Q.select_questions(llm_qs, count, target, weights)
            if qs:
                self._apply_age_delta(qs)
                return qs, "offline" if self.llm.offline else "llm"
        qs = Q.generate_offline(art.title, art.text, count, target,
                                weights)
        self._apply_age_delta(qs)
        return qs, "offline" if self.llm.offline else "offline-fallback"

    def _apply_age_delta(self, qs: list[Q.Question]) -> None:
        """Возрастная полоса сдвигает сложность каждого вопроса."""
        delta = PROF.age_difficulty_delta(self.get_profile())
        if delta:
            for q in qs:
                q.difficulty = max(1, min(3, q.difficulty + delta))

    def _insert_quiz(self, topic: str, art_title: str, article: str,
                     url: str, generator: str, qs: list[Q.Question],
                     *, kind: str = "topic", day_key: str | None = None,
                     thumbnail: str = "", mode: str = "normal",
                     preset: str = "", status: str = "draft") -> int:
        level = self.adaptation.get("difficulty_level")
        cur = self._conn.execute(
            "INSERT INTO quizzes(topic, article, title, url, generator, "
            "difficulty, questions, kind, day_key, thumbnail, mode, "
            "preset, status, created_ts) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (topic, article, art_title, url, generator, level,
             json.dumps([q.to_dict() for q in qs], ensure_ascii=False),
             kind, day_key, thumbnail, mode, preset, status,
             time.time()))
        self._conn.commit()
        return int(cur.lastrowid)

    async def create_quiz(self, topic: str,
                          mode: str = "normal") -> dict[str, Any]:
        """Полный конвейер: тема → статья → вопросы → викторина в БД."""
        topic = topic.strip()
        if not topic:
            raise ValueError("Пустая тема")
        if mode not in ("normal", "blitz"):
            raise ValueError("Неизвестный режим")
        count, target, weights, age_note = self._generation_params()
        art = await self._article(topic)
        qs, generator = await self._gen_for_article(art, count, target,
                                                    weights, age_note)
        if not qs:
            raise ValueError(f"Не удалось сгенерировать вопросы по «{topic}»")
        self._apply_provenance(qs, art)
        quiz_id = self._insert_quiz(
            topic, art.title, art.article, art.url, generator, qs,
            thumbnail=art.thumbnail, mode=mode)
        # Сигналы интереса: выбранная тема растёт, пропущенные — чуть падают.
        self._bump_topic(art.article, +0.15,
                         signal=f"выбрана тема «{art.title}»")
        rows = self._conn.execute("SELECT article FROM trend_cache").fetchall()
        for r in rows:
            # Сравнение по каноническому ключу: «X,_Y» и «X, Y» — одна тема.
            if topic_key(r["article"]) != topic_key(art.article):
                self._bump_topic(r["article"], -0.02,
                                 signal=f"пропущена при выборе «{art.title}»")
        self.memory.add(
            f"[викторина] создана по теме «{art.title}»: {len(qs)} вопросов, "
            f"генератор {generator}", type="quiz", importance=5)
        return self.quiz_view(quiz_id)

    # ------------------------------------------------------------------
    # Набор из 5 опросников на тему + провенанс + статусы готовности
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_provenance(qs: list[Q.Question], art: wiki.WikiArticle
                          ) -> None:
        """Привязка каждого вопроса к статье-источнику и фрагменту."""
        for q in qs:
            q.source = art.title
            q.source_url = art.url
            if not q.excerpt:
                q.excerpt = q.explanation

    async def _gen_for_preset(
        self, art: wiki.WikiArticle, preset: dict[str, Any],
        count: int, target: float, weights: dict[str, float],
        age_note: str, cands: list[Q.Question],
        used: set[str],
    ) -> tuple[list[Q.Question], str]:
        """Вопросы для одного пресета набора.

        Разрешённые типы получают усиленные веса (и LLM-хинт),
        запрещённые — почти нулевые; если разрешённый пул мал,
        добираем из остальных типов, чтобы опросник не остался
        пустым. Вопросы, уже вошедшие в другие опросники набора,
        исключаются (used — нормализованные тексты вопросов).
        """
        allowed = preset.get("qtypes")
        pw = {t: weights.get(t, 1.0)
              * (3.0 if (allowed and t in allowed)
                 else (0.05 if allowed else 1.0))
              for t in Q.QUESTION_TYPES}
        pt = max(1.0, min(3.0, target + preset["diff"]))
        llm_qs = await self._gen_llm(art.title, art.text, count, pt,
                                     pw, age_note)
        if llm_qs:
            pool = [q for q in llm_qs
                    if not allowed or q.qtype in allowed] or llm_qs
            pool = [q for q in pool
                    if Q.normalize_answer(q.question) not in used]
            qs = Q.select_questions(pool, count, pt, pw)
            if qs:
                self._apply_age_delta(qs)
                return qs, "offline" if self.llm.offline else "llm"
        # Офлайн-путь: кандидаты из текста с приоритетом типов пресета.
        pool = [q for q in cands
                if (not allowed or q.qtype in allowed)
                and Q.normalize_answer(q.question) not in used]
        qs = Q.select_questions(pool, count, pt, pw)
        if len(qs) < max(3, count - 2):
            pool = [q for q in cands
                    if Q.normalize_answer(q.question) not in used]
            qs = Q.select_questions(pool, count, pt, pw)
        self._apply_age_delta(qs)
        return qs, "offline" if self.llm.offline else "offline-fallback"

    @staticmethod
    def _check_questions(qs: list[Q.Question]) -> None:
        """Этап «проверка»: у каждого вопроса есть ответ и формат."""
        if not qs:
            raise ValueError("пустой список вопросов")
        for q in qs:
            if not q.question.strip() or not q.answer.strip():
                raise ValueError("вопрос без текста или ответа")

    async def create_quiz_batch(self, topic: str,
                                mode: str = "normal") -> dict[str, Any]:
        """Пять разных опросников по одной теме с поэтапным статусом.

        Этапы: materials (статья Wikipedia) → questions (по каждому
        пресету) → check (валидация). Сбой одного пресета не роняет
        остальные: он попадает в stages/errors, готовые опросники
        возвращаются в quizzes.
        """
        topic = topic.strip()
        if not topic:
            raise ValueError("Пустая тема")
        if mode not in ("normal", "blitz"):
            raise ValueError("Неизвестный режим")
        stages: list[dict[str, Any]] = []
        try:
            art = await self._article(topic)
        except Exception as e:
            stages.append({"stage": "materials", "ok": False,
                           "error": str(e)[:200]})
            return {"ok": False, "topic": topic, "stages": stages,
                    "error": f"Не удалось получить статью: {e}"[:300],
                    "quizzes": [], "materials": None}
        stages.append({"stage": "materials", "ok": True,
                       "detail": f"статья «{art.title}» "
                                 f"({len(art.text)} символов)"})
        count, target, weights, age_note = self._generation_params()
        cands = Q.offline_candidates(art.title, art.text)
        used: set[str] = set()
        quizzes: list[dict[str, Any]] = []
        errors: list[dict[str, Any]] = []
        for preset in QUIZ_PRESETS:
            key, label = preset["key"], preset["label"]
            try:
                qs, gen = await self._gen_for_preset(
                    art, preset, count, target, weights, age_note,
                    cands, used)
                self._check_questions(qs)
            except Exception as e:
                errors.append({"preset": key, "label": label,
                               "error": str(e)[:200]})
                stages.append({"stage": "questions", "preset": key,
                               "ok": False, "error": str(e)[:200]})
                continue
            self._apply_provenance(qs, art)
            for q in qs:
                used.add(Q.normalize_answer(q.question))
            qid = self._insert_quiz(
                topic, art.title, art.article, art.url, gen, qs,
                thumbnail=art.thumbnail, mode=mode, preset=key)
            quizzes.append(self.quiz_view(qid))
            stages.append({"stage": "questions", "preset": key,
                           "ok": True,
                           "detail": f"{label}: {len(qs)} вопросов "
                                     f"({gen})"})
        stages.append({"stage": "check", "ok": bool(quizzes),
                       "detail": f"готово {len(quizzes)} из "
                                 f"{len(QUIZ_PRESETS)} опросников"})
        if not quizzes:
            return {"ok": False, "topic": topic, "stages": stages,
                    "error": "Ни один опросник не собрался",
                    "quizzes": [], "materials": None}
        # Сигналы интереса — один раз на тему, а не на каждый опросник.
        self._bump_topic(art.article, +0.15,
                         signal=f"выбрана тема «{art.title}» (набор)")
        rows = self._conn.execute(
            "SELECT article FROM trend_cache").fetchall()
        for r in rows:
            if topic_key(r["article"]) != topic_key(art.article):
                self._bump_topic(r["article"], -0.02,
                                 signal=f"пропущена при выборе «{art.title}»")
        self.memory.add(
            f"[викторина] набор из {len(quizzes)} опросников по теме "
            f"«{art.title}»", type="quiz", importance=5)
        return {"ok": True, "topic": topic, "article": art.article,
                "title": art.title, "quizzes": quizzes, "stages": stages,
                "errors": errors,
                "materials": self.topic_materials(art.article)}

    # ------------------------------------------------------------------
    # Исходные материалы темы и провенанс вопросов
    # ------------------------------------------------------------------

    def topic_materials(self, article: str) -> dict[str, Any]:
        """Материалы темы: статья-источник, показатели популярности,
        объяснение «почему тема популярна»."""
        row = self._conn.execute(
            "SELECT * FROM trend_cache WHERE article=?",
            (article,)).fetchone()
        art = self._conn.execute(
            "SELECT * FROM article_cache WHERE article=?",
            (article,)).fetchone()
        views = int(row["views"]) if row else 0
        rank = int(row["rank"]) if row else 0
        demo = bool(row["demo"]) if row else art is None
        day = self._meta_get("trend_day") or ""
        if demo:
            note = ("Демо-тема из фикстур (Wikipedia недоступна): "
                    "показатель просмотров условный.")
        elif rank:
            note = (f"Статья в топ-{rank} самых просматриваемых материалов "
                    f"русской Wikipedia"
                    + (f" за {day}" if day else "")
                    + f" — {views:,} просмотров. popularity растёт, "
                      "когда тема в новостях и в сети.")
        else:
            note = ("Тема выбрана вне сводки трендов — показатели "
                    "популярности недоступны.")
        return {
            "article": article,
            "title": (art["title"] if art else
                      (row["title"] if row else article)),
            "url": (art["url"] if art else "") or
                   f"https://ru.wikipedia.org/wiki/"
                   f"{article.replace(' ', '_')}",
            "image": (art["thumbnail"] if art else "") or "",
            "summary": (art["summary"] if art else "") or "",
            "views": views, "rank": rank, "demo": demo,
            "popularity_note": note,
        }

    def quiz_materials(self, quiz_id: int) -> dict[str, Any]:
        """Материалы конкретного опросника: статья + использованные
        фрагменты-основания вопросов (провенанс)."""
        row = self._quiz_row(quiz_id)
        view = self.quiz_view(quiz_id)
        fragments: list[dict[str, str]] = []
        seen: set[str] = set()
        for qd in json.loads(row["questions"]):
            ex = str(qd.get("excerpt") or qd.get("explanation") or "")
            url = str(qd.get("source_url") or row["url"] or "")
            key = Q.normalize_answer(ex)
            if not ex or key in seen:
                continue
            seen.add(key)
            fragments.append({"excerpt": ex[:300], "url": url})
            if len(fragments) >= 15:
                break
        mats = self.topic_materials(row["article"])
        mats.update({
            "quiz_id": quiz_id,
            "generator": row["generator"],
            "preset": row["preset"] or "",
            "preset_label": QUIZ_PRESET_LABELS.get(row["preset"], ""),
            "status": row["status"] or "draft",
            "questions_count": len(json.loads(row["questions"])),
            "fragments": fragments,
            "quiz_view": {"id": view["id"], "title": view["title"],
                          "status": view["status"],
                          "preset_label": view["preset_label"]},
        })
        return mats

    # ------------------------------------------------------------------
    # Прохождение
    # ------------------------------------------------------------------

    def _quiz_row(self, quiz_id: int) -> sqlite3.Row:
        row = self._conn.execute(
            "SELECT * FROM quizzes WHERE id=?", (quiz_id,)).fetchone()
        if row is None:
            raise KeyError("Викторина не найдена")
        return row

    def _marks(self, quiz_id: int) -> dict[int, dict[str, Any]]:
        rows = self._conn.execute(
            "SELECT * FROM question_marks WHERE quiz_id=?",
            (quiz_id,)).fetchall()
        return {r["q_index"]: {"rating": r["rating"],
                               "flagged": bool(r["flagged"])}
                for r in rows}

    def quiz_view(self, quiz_id: int, *, editor: bool = False
                  ) -> dict[str, Any]:
        row = self._quiz_row(quiz_id)
        qs = [Q.Question.from_dict(d) for d in json.loads(row["questions"])]
        marks = self._marks(quiz_id)
        items = []
        for i, q in enumerate(qs):
            it = {
                "i": i, "question": q.question, "qtype": q.qtype,
                "format": q.format, "difficulty": q.difficulty,
                "source": q.source, "source_url": q.source_url,
                "excerpt": q.excerpt,
                "flagged": q.flagged or marks.get(i, {}).get("flagged"),
                "rating": marks.get(i, {}).get("rating"),
                "options": Q.options_for(q, quiz_id * 1000 + i),
            }
            if editor:
                # Редактору видны эталонные ответы и дистракторы —
                # нужно для исправления вопросов.
                it.update(answer=q.answer,
                          distractors=list(q.distractors),
                          explanation=q.explanation)
            items.append(it)
        return {
            "id": row["id"], "topic": row["topic"], "title": row["title"],
            "url": row["url"], "generator": row["generator"],
            "difficulty": row["difficulty"], "created_ts": row["created_ts"],
            "kind": row["kind"], "day_key": row["day_key"],
            "mode": row["mode"], "image": row["thumbnail"] or "",
            "preset": row["preset"] or "",
            "preset_label": QUIZ_PRESET_LABELS.get(row["preset"], ""),
            "status": row["status"] or "draft",
            "status_label": QUIZ_STATUS_LABELS.get(
                row["status"] or "draft", "черновик"),
            "blitz_seconds": BLITZ_SECONDS if row["mode"] == "blitz" else 0,
            "questions": items,
            "attempts": self._attempt_count(quiz_id),
        }

    def _attempt_count(self, quiz_id: int) -> int:
        return int(self._conn.execute(
            "SELECT COUNT(*) FROM attempts WHERE quiz_id=?",
            (quiz_id,)).fetchone()[0])

    def check(self, quiz_id: int, index: int,
              chosen: str | None) -> dict[str, Any]:
        """Проверка одного ответа без записи попытки (мгновенный фидбек)."""
        row = self._quiz_row(quiz_id)
        qs = [Q.Question.from_dict(d) for d in json.loads(row["questions"])]
        if not 0 <= index < len(qs):
            raise KeyError("Вопрос не найден")
        q = qs[index]
        return {"correct": Q.answer_correct(q, chosen), "answer": q.answer,
                "explanation": q.explanation}

    def submit(
        self, quiz_id: int,
        answers: list[str | None],
        *,
        times: list[float | None] | None = None,
        skips: list[int] | None = None,
        ratings: dict[str, int] | None = None,
        lifelines: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Оценка ответов, очки/комбо, запись попытки и адаптация."""
        row = self._quiz_row(quiz_id)
        qs = [Q.Question.from_dict(d) for d in json.loads(row["questions"])]
        mode = row["mode"] or "normal"
        scored = score_quiz(qs, answers, times=times,
                            skips=set(skips or []), mode=mode)
        results = scored["results"]
        score, total = scored["score"], len(qs)
        acc = score / total if total else 0.0
        self._conn.execute(
            "INSERT INTO attempts(quiz_id, finished_ts, score, total, "
            "detail, points, best_combo, mode) VALUES (?,?,?,?,?,?,?,?)",
            (quiz_id, time.time(), score, total,
             json.dumps({**scored, "lifelines": lifelines or {}},
                        ensure_ascii=False),
             scored["points"], scored["best_combo"], mode))
        self._conn.commit()
        # --- адаптация (пропущенные вопросы не считаются ошибкой) ---
        per_type: dict[str, tuple[int, int]] = {}
        for r, q in zip(results, qs):
            if r["skipped"]:
                continue
            c, n = per_type.get(q.qtype, (0, 0))
            per_type[q.qtype] = (c + int(r["correct"]), n + 1)
        sig = f"викторина «{row['title']}»: верно {score}/{total}"
        if acc >= 0.75:
            self.adaptation.adjust("difficulty_level", +0.10, signal=sig)
        elif acc <= 0.40:
            self.adaptation.adjust("difficulty_level", -0.10, signal=sig)
        for t, (c, n) in per_type.items():
            t_acc = c / n
            if t_acc < 0.5:
                self.adaptation.adjust(
                    f"qtype:{t}", +0.20,
                    signal=f"ошибки по типу «{t}» ({c}/{n})")
            elif t_acc == 1.0:
                self.adaptation.adjust(
                    f"qtype:{t}", -0.10,
                    signal=f"тип «{t}» без ошибок ({c}/{n})")
        self._bump_topic(row["article"], +0.05,
                         signal=f"пройдена викторина «{row['title']}»")
        # --- карточки повторения: ошибки → новые, верные → двигают ---
        for r, q in zip(results, qs):
            if r["skipped"]:
                continue
            if r["correct"]:
                self._card_answered(q, quality=4)
            else:
                self._card_answered(q, quality=1, quiz_id=quiz_id)
        # --- оценки вопросов, переданные с попыткой ---
        for k, v in (ratings or {}).items():
            try:
                self.rate_question(quiz_id, int(k), int(v))
            except (ValueError, KeyError):
                continue
        self.memory.add(
            f"[викторина] «{row['title']}» — {score}/{total}, "
            f"{scored['points']} очков, комбо x{scored['best_combo']}",
            type="quiz", importance=6)
        return {
            "quiz_id": quiz_id, "score": score, "total": total,
            "accuracy": round(acc, 3), "points": scored["points"],
            "best_combo": scored["best_combo"], "mode": mode,
            "difficulty_level": round(
                self.adaptation.get("difficulty_level"), 3),
            "results": results,
        }

    # ------------------------------------------------------------------
    # Лайфлайны
    # ------------------------------------------------------------------

    def fifty_fifty(self, quiz_id: int, index: int) -> dict[str, Any]:
        """«50/50»: оставляет верный ответ и один неверный вариант."""
        row = self._quiz_row(quiz_id)
        qs = [Q.Question.from_dict(d) for d in json.loads(row["questions"])]
        if not 0 <= index < len(qs):
            raise KeyError("Вопрос не найден")
        q = qs[index]
        if q.format != "choice":
            raise ValueError("50/50 применяется к вопросам с вариантами")
        opts = Q.options_for(q, quiz_id * 1000 + index)
        distr = next((o for o in opts if o != q.answer), None)
        keep = {q.answer, distr}
        return {"options": [o for o in opts if o in keep]}

    # ------------------------------------------------------------------
    # Повторение ошибок (SM-2 lite)
    # ------------------------------------------------------------------

    def _card_answered(self, q: Q.Question, *, quality: int,
                       quiz_id: int | None = None) -> None:
        """Фиксирует ответ на карточке (или заводит новую при ошибке)."""
        qkey = Q.normalize_answer(q.question)
        row = self._conn.execute(
            "SELECT * FROM review_cards WHERE qkey=?", (qkey,)).fetchone()
        now = time.time()
        if row is None:
            if quality >= 3:
                return  # верный ответ по неизвестной карточке — не нужна
            self._conn.execute(
                "INSERT INTO review_cards(qkey, quiz_id, question, ef, "
                "reps, lapses, interval_days, due_ts, created_ts, last_ts) "
                "VALUES (?,?,?,?,?,?,?,?,?,?)",
                (qkey, quiz_id, json.dumps(q.to_dict(), ensure_ascii=False),
                 2.5, 0, 1, 0.0, now, now, now))
        else:
            ef, reps, interval = sm2_step(row["ef"], row["reps"],
                                          row["interval_days"], quality)
            lapses = row["lapses"] + (1 if quality < 3 else 0)
            self._conn.execute(
                "UPDATE review_cards SET ef=?, reps=?, lapses=?, "
                "interval_days=?, due_ts=?, last_ts=? WHERE id=?",
                (ef, reps, lapses, interval, now + interval * 86400,
                 now, row["id"]))
        self._conn.commit()

    def review_due(self, limit: int = 20) -> dict[str, Any]:
        """Карточки на повторение: due сейчас + общая статистика."""
        now = time.time()
        rows = self._conn.execute(
            "SELECT * FROM review_cards WHERE due_ts<=? ORDER BY due_ts "
            "LIMIT ?", (now, limit)).fetchall()
        cards = []
        for r in rows:
            q = Q.Question.from_dict(json.loads(r["question"]))
            cards.append({
                "id": r["id"], "question": q.question, "qtype": q.qtype,
                "format": q.format, "difficulty": q.difficulty,
                "source": q.source,
                "options": Q.options_for(q, r["id"]),
                "reps": r["reps"], "lapses": r["lapses"],
                "interval_days": round(r["interval_days"], 2),
                "due_ts": r["due_ts"],
            })
        total = int(self._conn.execute(
            "SELECT COUNT(*) FROM review_cards").fetchone()[0])
        upcoming = self._conn.execute(
            "SELECT due_ts FROM review_cards WHERE due_ts>? "
            "ORDER BY due_ts LIMIT 1", (now,)).fetchone()
        return {"cards": cards, "due": len(cards), "total": total,
                "next_due_ts": upcoming["due_ts"] if upcoming else None}

    def review_answer(self, card_id: int, chosen: str | None
                      ) -> dict[str, Any]:
        """Ответ на карточку повторения: оценка двигает интервал SM-2."""
        row = self._conn.execute(
            "SELECT * FROM review_cards WHERE id=?", (card_id,)).fetchone()
        if row is None:
            raise KeyError("Карточка не найдена")
        q = Q.Question.from_dict(json.loads(row["question"]))
        ok = Q.answer_correct(q, chosen)
        ef, reps, interval = sm2_step(row["ef"], row["reps"],
                                      row["interval_days"], 4 if ok else 1)
        now = time.time()
        self._conn.execute(
            "UPDATE review_cards SET ef=?, reps=?, lapses=?, "
            "interval_days=?, due_ts=?, last_ts=? WHERE id=?",
            (ef, reps, row["lapses"] + (0 if ok else 1), interval,
             now + interval * 86400, now, card_id))
        self._conn.commit()
        return {
            "correct": ok, "answer": q.answer,
            "explanation": q.explanation, "reps": reps,
            "interval_days": round(interval, 3),
            "due_ts": now + interval * 86400,
            "remaining_due": int(self._conn.execute(
                "SELECT COUNT(*) FROM review_cards WHERE due_ts<=?",
                (now,)).fetchone()[0]),
        }

    # ------------------------------------------------------------------
    # Викторина дня
    # ------------------------------------------------------------------

    async def daily(self, mode: str = "normal") -> dict[str, Any]:
        """Смешанная викторина из топ-трендов дня, одна на дату."""
        if mode not in ("normal", "blitz"):
            raise ValueError("Неизвестный режим")
        await self.refresh_trends()
        day = self._meta_get("trend_day") or date.today().isoformat()
        row = self._conn.execute(
            "SELECT id FROM quizzes WHERE kind='daily' AND day_key=?",
            (day,)).fetchone()
        if row:
            view = self.quiz_view(row["id"])
            view["daily_existing"] = True
            return view
        topics = self._conn.execute(
            "SELECT article, title FROM trend_cache ORDER BY rank "
            "LIMIT ?", (DAILY_TOPICS,)).fetchall()
        if not topics:
            raise ValueError("Нет тем для викторины дня")
        count, target, weights, age_note = self._generation_params()
        qs_all: list[Q.Question] = []
        titles, thumb, first_article = [], "", ""
        for t in topics:
            try:
                art = await self._article(t["article"])
            except Exception:
                continue
            qs, gen = await self._gen_for_article(
                art, DAILY_PER_TOPIC, target, weights, age_note)
            self._apply_provenance(qs, art)
            qs_all += qs
            titles.append(art.title)
            thumb = thumb or art.thumbnail
            first_article = first_article or art.article
        if not qs_all:
            raise ValueError("Не удалось собрать викторину дня")
        title = "Викторина дня " + day
        quiz_id = self._insert_quiz(
            f"daily:{day}", title, first_article, "", gen, qs_all,
            kind="daily", day_key=day, thumbnail=thumb, mode=mode)
        for t in topics:
            self._bump_topic(t["article"], +0.05,
                             signal="вошла в викторину дня")
        self.memory.add(
            f"[викторина дня] {day}: {len(qs_all)} вопросов по "
            f"{len(titles)} темам", type="quiz", importance=6)
        return self.quiz_view(quiz_id)

    def daily_history(self) -> dict[str, Any]:
        """Прохождения викторин дня по датам."""
        rows = self._conn.execute(
            "SELECT q.id, q.day_key, q.created_ts, COUNT(a.id) AS att, "
            "MAX(CAST(a.score AS REAL)/a.total) AS best, "
            "MAX(a.points) AS points "
            "FROM quizzes q LEFT JOIN attempts a ON a.quiz_id=q.id "
            "WHERE q.kind='daily' GROUP BY q.id ORDER BY q.day_key DESC"
        ).fetchall()
        return {"days": [{
            "quiz_id": r["id"], "day": r["day_key"],
            "created_ts": r["created_ts"], "attempts": r["att"],
            "best": round(r["best"], 3) if r["best"] is not None else None,
            "points": r["points"] or 0,
        } for r in rows]}

    # ------------------------------------------------------------------
    # Редактор викторины и оценки вопросов
    # ------------------------------------------------------------------

    def _load_qs(self, row: sqlite3.Row) -> list[Q.Question]:
        return [Q.Question.from_dict(d)
                for d in json.loads(row["questions"])]

    def _save_qs(self, quiz_id: int, qs: list[Q.Question]) -> None:
        self._conn.execute(
            "UPDATE quizzes SET questions=? WHERE id=?",
            (json.dumps([q.to_dict() for q in qs], ensure_ascii=False),
             quiz_id))
        self._conn.commit()

    def delete_question(self, quiz_id: int, index: int) -> dict[str, Any]:
        row = self._quiz_row(quiz_id)
        qs = self._load_qs(row)
        if not 0 <= index < len(qs):
            raise KeyError("Вопрос не найден")
        if len(qs) <= 1:
            raise ValueError("Нельзя удалить последний вопрос")
        removed = qs.pop(index)
        self._save_qs(quiz_id, qs)
        self.memory.add(
            f"[редактор] удалён вопрос из «{row['title']}»: "
            f"{removed.question[:60]}", type="quiz", importance=3)
        return self.quiz_view(quiz_id)

    async def regenerate_question(self, quiz_id: int,
                                  index: int) -> dict[str, Any]:
        """Перегенерация одного вопроса по статье-источнику."""
        row = self._quiz_row(quiz_id)
        qs = self._load_qs(row)
        if not 0 <= index < len(qs):
            raise KeyError("Вопрос не найден")
        old = qs[index]
        art = await self._article(old.source or row["article"])
        _, target = self._quiz_size()
        weights = self._type_weights()
        cands = [c for c in Q.offline_candidates(art.title, art.text)
                 if c.qtype == old.qtype] or \
            Q.offline_candidates(art.title, art.text)
        have = {Q.normalize_answer(x.question) for x in qs}
        fresh = [c for c in cands
                 if Q.normalize_answer(c.question) not in have]
        if not fresh:
            raise ValueError("Не нашлось замены для вопроса")
        fresh.sort(key=lambda q: -q.rank)
        new = fresh[0]
        new.source = art.title
        new.source_url = art.url
        new.excerpt = new.explanation
        qs[index] = new
        self._save_qs(quiz_id, qs)
        self.memory.add(
            f"[редактор] перегенерирован вопрос {index + 1} "
            f"в «{row['title']}»", type="quiz", importance=3)
        return self.quiz_view(quiz_id)

    def flag_question(self, quiz_id: int, index: int) -> dict[str, Any]:
        """«Плохой вопрос»: метка + сигнал в веса типа."""
        row = self._quiz_row(quiz_id)
        qs = self._load_qs(row)
        if not 0 <= index < len(qs):
            raise KeyError("Вопрос не найден")
        q = qs[index]
        q.flagged = True
        self._save_qs(quiz_id, qs)
        self._conn.execute(
            "INSERT INTO question_marks(quiz_id, q_index, flagged, ts) "
            "VALUES (?,?,1,?) ON CONFLICT(quiz_id, q_index) DO UPDATE "
            "SET flagged=1, ts=excluded.ts",
            (quiz_id, index, time.time()))
        self._conn.commit()
        self.adaptation.adjust(
            f"qtype:{q.qtype}", -0.10,
            signal=f"вопрос «{q.question[:50]}» помечен плохим")
        return self.quiz_view(quiz_id)

    def add_question(self, quiz_id: int, item: dict[str, Any]
                     ) -> dict[str, Any]:
        """Ручное добавление своего вопроса в викторину."""
        row = self._quiz_row(quiz_id)
        qs = self._load_qs(row)
        question = str(item.get("question") or "").strip()
        answer = str(item.get("answer") or "").strip()
        if len(question) < 5 or not answer:
            raise ValueError("Нужны текст вопроса и ответ")
        qtype = str(item.get("qtype") or "факт")
        if qtype not in Q.QUESTION_TYPES:
            qtype = "факт"
        distractors = [str(d).strip() for d in item.get("distractors", [])
                       if str(d).strip()]
        if qtype == "верно/неверно":
            answer = "Неверно" if Q.normalize_answer(answer) in \
                {"неверно", "нет", "ложь"} else "Верно"
            distractors = ["Неверно" if answer == "Верно" else "Верно"]
        elif qtype != "текст" and len(distractors) < 2:
            raise ValueError("Для вопроса с вариантами нужно "
                             "минимум 2 неверных варианта")
        qs.append(Q.Question(
            question=question[:400], answer=answer[:120],
            distractors=distractors[:3],
            explanation=str(item.get("explanation") or "")[:400],
            qtype=qtype, difficulty=int(item.get("difficulty") or 2),
            source=row["title"], source_url=row["url"] or "",
            excerpt=str(item.get("explanation") or "")[:400]))
        self._save_qs(quiz_id, qs)
        self.memory.add(
            f"[редактор] добавлен свой вопрос в «{row['title']}»: "
            f"{question[:60]}", type="quiz", importance=4)
        return self.quiz_view(quiz_id)

    def rate_question(self, quiz_id: int, index: int,
                      rating: int) -> dict[str, Any]:
        """Палец вверх/вниз: агрегат идёт в веса типа и темы."""
        if rating not in (-1, 1):
            raise ValueError("Оценка должна быть 1 или -1")
        row = self._quiz_row(quiz_id)
        qs = self._load_qs(row)
        if not 0 <= index < len(qs):
            raise KeyError("Вопрос не найден")
        q = qs[index]
        self._conn.execute(
            "INSERT INTO question_marks(quiz_id, q_index, rating, ts) "
            "VALUES (?,?,?,?) ON CONFLICT(quiz_id, q_index) DO UPDATE "
            "SET rating=excluded.rating, ts=excluded.ts",
            (quiz_id, index, rating, time.time()))
        self._conn.commit()
        mark = "👍" if rating > 0 else "👎"
        self.adaptation.adjust(
            f"qtype:{q.qtype}", 0.02 if rating > 0 else -0.05,
            signal=f"оценка {mark} вопроса «{q.question[:40]}»")
        self._bump_topic(
            row["article"], 0.03 if rating > 0 else -0.02,
            signal=f"оценка {mark} вопроса в «{row['title']}»")
        return {"ok": True, "index": index, "rating": rating}

    def set_status(self, quiz_id: int, status: str) -> dict[str, Any]:
        """Готовность к публикации: draft → in_review → ready.

        Хранится в БД вместе с викториной, видна в списках и
        переживает экспорт/импорт. Реальной публикации нет —
        только редакционный статус.
        """
        if status not in QUIZ_STATUSES:
            raise ValueError(
                "Статус должен быть одним из: " + ", ".join(QUIZ_STATUSES))
        row = self._quiz_row(quiz_id)
        if (row["status"] or "draft") == status:
            return self.quiz_view(quiz_id)
        self._conn.execute(
            "UPDATE quizzes SET status=? WHERE id=?", (status, quiz_id))
        self._conn.commit()
        self.memory.add(
            f"[редактор] «{row['title']}»: статус → "
            f"{QUIZ_STATUS_LABELS[status]}", type="quiz", importance=4)
        return self.quiz_view(quiz_id)

    def update_question(self, quiz_id: int, index: int,
                        item: dict[str, Any]) -> dict[str, Any]:
        """Исправление вопроса/ответа редактором.

        Правки сохраняются в JSON викторины, поэтому следующее
        прохождение и карточки повторения видят уже новый вариант.
        """
        row = self._quiz_row(quiz_id)
        qs = self._load_qs(row)
        if not 0 <= index < len(qs):
            raise KeyError("Вопрос не найден")
        q = qs[index]
        question = str(item.get("question") or q.question).strip()
        answer = str(item.get("answer") or q.answer).strip()
        if len(question) < 5 or not (1 <= len(answer) <= 120):
            raise ValueError("Нужны текст вопроса (от 5 знаков) и ответ")
        qtype = str(item.get("qtype") or q.qtype)
        if qtype not in Q.QUESTION_TYPES:
            raise ValueError("Неизвестный тип вопроса")
        if "distractors" in item:
            distractors = [str(d).strip() for d in item["distractors"]
                           if str(d).strip()][:3]
        else:
            distractors = list(q.distractors)
        if qtype == "верно/неверно":
            answer = "Неверно" if Q.normalize_answer(answer) in \
                {"неверно", "нет", "ложь"} else "Верно"
            distractors = ["Неверно" if answer == "Верно" else "Верно"]
        elif qtype != "текст" and len(distractors) < 2:
            raise ValueError("Для вопроса с вариантами нужно "
                             "минимум 2 неверных варианта")
        try:
            difficulty = int(item.get("difficulty", q.difficulty))
        except (TypeError, ValueError):
            difficulty = q.difficulty
        new = Q.Question(
            question=question[:400], answer=answer[:120],
            distractors=distractors, qtype=qtype,
            difficulty=max(1, min(3, difficulty)),
            explanation=str(item.get("explanation")
                            if "explanation" in item else q.explanation)[:400],
            accepted=list(q.accepted or []), flagged=q.flagged,
            source=q.source or row["title"],
            source_url=q.source_url or row["url"] or "",
            excerpt=q.excerpt or q.explanation)
        qs[index] = new
        self._save_qs(quiz_id, qs)
        self.memory.add(
            f"[редактор] исправлен вопрос {index + 1} "
            f"в «{row['title']}»", type="quiz", importance=4)
        return self.quiz_view(quiz_id)

    # ------------------------------------------------------------------
    # Статистика
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, Any]:
        """Дашборд: точность по темам и типам, активность, рекорды."""
        by_type: dict[str, dict[str, int]] = {}
        by_topic: dict[str, dict[str, int]] = {}
        days: dict[str, dict[str, int]] = {}
        best = {"points": 0, "combo": 0, "accuracy": 0.0}
        n_att = 0
        rows = self._conn.execute(
            "SELECT a.*, q.title, q.article FROM attempts a "
            "JOIN quizzes q ON q.id=a.quiz_id "
            "ORDER BY a.finished_ts").fetchall()
        for r in rows:
            n_att += 1
            best["points"] = max(best["points"], r["points"])
            best["combo"] = max(best["combo"], r["best_combo"])
            if r["total"]:
                best["accuracy"] = max(best["accuracy"],
                                       r["score"] / r["total"])
            day = time.strftime("%Y-%m-%d",
                                time.localtime(r["finished_ts"]))
            d = days.setdefault(day, {"attempts": 0, "ok": 0, "total": 0,
                                      "points": 0})
            d["attempts"] += 1
            d["ok"] += r["score"]
            d["total"] += r["total"]
            d["points"] += r["points"]
            t = by_topic.setdefault(r["title"], {"ok": 0, "n": 0})
            detail = json.loads(r["detail"])
            items = detail["results"] if isinstance(detail, dict) \
                else detail
            for item in items:
                if item.get("skipped"):
                    continue
                t["n"] += 1
                t["ok"] += int(item["correct"])
                s = by_type.setdefault(item["qtype"], {"ok": 0, "n": 0})
                s["n"] += 1
                s["ok"] += int(item["correct"])
        review = self._conn.execute(
            "SELECT COUNT(*) AS n, SUM(due_ts<=?) AS due "
            "FROM review_cards", (time.time(),)).fetchone()
        return {
            "attempts": n_att,
            "quizzes": int(self._conn.execute(
                "SELECT COUNT(*) FROM quizzes").fetchone()[0]),
            "by_type": [{"type": k, **v,
                         "accuracy": round(v["ok"] / v["n"], 3)}
                        for k, v in sorted(by_type.items())
                        if v["n"]],
            "by_topic": [{"topic": k, **v,
                          "accuracy": round(v["ok"] / v["n"], 3)}
                         for k, v in sorted(by_topic.items(),
                                            key=lambda kv: -kv[1]["n"])
                         if v["n"]],
            "days": [{"day": k, **v} for k, v in sorted(days.items())],
            "best": {"points": best["points"], "combo": best["combo"],
                     "accuracy": round(best["accuracy"], 3)},
            "review": {"total": int(review["n"] or 0),
                       "due": int(review["due"] or 0)},
        }

    def result(self, quiz_id: int) -> dict[str, Any]:
        """Последняя попытка с разбором (для истории)."""
        self._quiz_row(quiz_id)
        row = self._conn.execute(
            "SELECT * FROM attempts WHERE quiz_id=? ORDER BY id DESC "
            "LIMIT 1", (quiz_id,)).fetchone()
        if row is None:
            raise KeyError("Попыток ещё не было")
        detail = json.loads(row["detail"])
        results = detail["results"] if isinstance(detail, dict) else detail
        return {"quiz_id": quiz_id, "score": row["score"],
                "total": row["total"], "finished_ts": row["finished_ts"],
                "points": row["points"], "best_combo": row["best_combo"],
                "mode": row["mode"],
                "results": results}

    # ------------------------------------------------------------------
    # История и адаптация
    # ------------------------------------------------------------------

    def history(self) -> dict[str, Any]:
        rows = self._conn.execute(
            "SELECT q.*, COUNT(a.id) AS attempts, "
            "MAX(CAST(a.score AS REAL)/a.total) AS best, "
            "(SELECT CAST(score AS REAL)/total FROM attempts "
            " WHERE quiz_id=q.id ORDER BY id DESC LIMIT 1) AS last "
            "FROM quizzes q LEFT JOIN attempts a ON a.quiz_id=q.id "
            "GROUP BY q.id ORDER BY q.id DESC").fetchall()
        return {"quizzes": [{
            "id": r["id"], "topic": r["topic"], "title": r["title"],
            "generator": r["generator"], "difficulty": r["difficulty"],
            "created_ts": r["created_ts"], "kind": r["kind"],
            "day_key": r["day_key"], "mode": r["mode"],
            "preset": r["preset"] or "",
            "preset_label": QUIZ_PRESET_LABELS.get(r["preset"] or "", ""),
            "status": r["status"] or "draft",
            "status_label": QUIZ_STATUS_LABELS.get(
                r["status"] or "draft", "черновик"),
            "questions": len(json.loads(r["questions"])),
            "attempts": r["attempts"],
            "best": round(r["best"], 3) if r["best"] is not None else None,
            "last": round(r["last"], 3) if r["last"] is not None else None,
        } for r in rows]}

    def _type_stats(self) -> dict[str, dict[str, int]]:
        """Суммарная точность по типам вопросов из всех попыток."""
        stats: dict[str, dict[str, int]] = {}
        for row in self._conn.execute("SELECT detail FROM attempts"):
            detail = json.loads(row["detail"])
            items = detail["results"] if isinstance(detail, dict) \
                else detail
            for r in items:
                if r.get("skipped"):
                    continue
                s = stats.setdefault(r["qtype"], {"ok": 0, "n": 0})
                s["n"] += 1
                s["ok"] += int(r["correct"])
        return stats

    def adaptation_snapshot(self) -> dict[str, Any]:
        stats = self._type_stats()
        topic_params = {k: v for k, v in self.adaptation.get_all().items()
                        if k.startswith("topic:")}
        return {
            "initial": self.adaptation.initial(),
            "current": self.adaptation.get_all(),
            "journal": [
                {"ts": e.ts, "name": e.name, "old_value": e.old_value,
                 "new_value": e.new_value, "signal": e.signal}
                for e in self.adaptation.journal(limit=300)],
            "difficulty_level": round(
                self.adaptation.get("difficulty_level"), 3),
            "types": [{
                "type": t, "weight": round(self.adaptation.get(f"qtype:{t}"), 3),
                "ok": stats.get(t, {}).get("ok", 0),
                "n": stats.get(t, {}).get("n", 0),
            } for t in Q.QUESTION_TYPES],
            "topics": [{
                "topic": k[len("topic:"):], "interest": round(v, 3)}
                for k, v in sorted(topic_params.items(),
                                   key=lambda kv: -kv[1])],
            "stats": {
                "quizzes": int(self._conn.execute(
                    "SELECT COUNT(*) FROM quizzes").fetchone()[0]),
                "attempts": int(self._conn.execute(
                    "SELECT COUNT(*) FROM attempts").fetchone()[0]),
            },
            "memory": [{"text": r.text, "type": r.type, "ts": r.ts}
                       for r in self.memory.last(15)],
        }

    def reset_adaptation(self) -> dict[str, Any]:
        """Сброс: сложность и веса типов → начальные, интересы тем → 0.5."""
        self.adaptation.reset(signal="сброс адаптации через UI")
        for name in self.adaptation.get_all():
            if name.startswith("topic:"):
                self.adaptation.set(name, TOPIC_DEFAULT,
                                    signal="сброс адаптации через UI")
        return {"ok": True, "current": self.adaptation.get_all()}
