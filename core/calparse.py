"""Офлайн-разбор русского естественно-язычного ввода в событие календаря.

Понимает: «завтра в 15:00 встреча с Петей», «каждый понедельник в 9
зарядка», «12.05 в 18:30 ужин с мамой», «в пятницу вечером кино».
При наличии LLM движок сначала пробует её (см. engine.parse_event),
этот модуль — детерминированный фолбэк.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timedelta

WEEKDAYS: dict[str, int] = {
    "понедельник": 0, "вторник": 1, "сред": 2, "четверг": 3,
    "пятниц": 4, "суббот": 5, "воскресен": 6,
}
# Общепринятые сокращения дней недели — только как отдельные слова.
WEEKDAY_ABBR: dict[str, int] = {
    "пн": 0, "вт": 1, "ср": 2, "чт": 3, "пт": 4, "сб": 5, "вс": 6,
}
# «сред» — стем среды, но префикс и у «среди/средний/средство».
_WEDNESDAY_RE = re.compile(r"сред(?:а|у|ы|е|ой|ою|ам|ах|ами|ь)?$")
_NOT_WEEKDAY = {"среди", "средство", "средства"}
MONTHS: dict[str, int] = {
    "январ": 1, "феврал": 2, "март": 3, "апрел": 4, "ма": 5, "июн": 6,
    "июл": 7, "август": 8, "сентябр": 9, "октябр": 10, "ноябр": 11,
    "декабр": 12,
}
DAY_WORDS = {"сегодня": 0, "завтра": 1, "послезавтра": 2}
_EVENING = {"дня", "днём", "вечера", "вечером"}


@dataclass
class ParsedEvent:
    title: str
    start_ts: float
    repeat_weekdays: list[int] = field(default_factory=list)


def _weekday_of(token: str) -> int | None:
    """День недели для слова или None (полные формы + сокращения)."""
    token = token.lower()
    if token in WEEKDAY_ABBR:
        return WEEKDAY_ABBR[token]
    if token in _NOT_WEEKDAY:
        return None
    for name, dow in WEEKDAYS.items():
        if token.startswith(name):
            # «сред» — стем среды; «средний», «среди» — нет.
            if name == "сред" and not _WEDNESDAY_RE.fullmatch(token):
                continue
            return dow
    return None


def _weekdays_in(text: str) -> list[int]:
    """Все упомянутые дни недели (совпадение по началу слова)."""
    found = {_weekday_of(token)
             for token in re.findall(r"[а-яё]+", text.lower())}
    found.discard(None)
    return sorted(found)


def _extract_time(text: str) -> tuple[int | None, int, str]:
    """Время из текста: «в 15:30», «в 9», «в 3 часа дня», «9:00».
    Возвращает (час или None, минута, текст без совпадения)."""
    m = re.search(r"\b(?:в\s+)?(\d{1,2})[:.](\d{2})\b", text, re.IGNORECASE)
    if m:
        return int(m.group(1)) % 24, int(m.group(2)), \
            text[:m.start()] + " " + text[m.end():]
    m = re.search(
        r"\bв\s+(\d{1,2})(?:\s*(?:часа?|ч)\.?)?"
        r"(?:\s*(утра|утром|дня|днём|вечера|вечером|ночи|ночью))?\b",
        text, re.IGNORECASE)
    if m:
        hour = int(m.group(1))
        if (m.group(2) or "").lower() in _EVENING and hour < 12:
            hour += 12
        return hour % 24, 0, text[:m.start()] + " " + text[m.end():]
    m = re.search(r"\b(утром|вечером|днём|ночью)\b", text, re.IGNORECASE)
    if m:
        hour = {"утром": 8, "днём": 13, "вечером": 19,
                "ночью": 0}[m.group(1).lower()]
        return hour, 0, text[:m.start()] + " " + text[m.end():]
    return None, 0, text


def _extract_date(rest: str, now_dt: datetime
                  ) -> tuple[datetime | None, str]:
    """Явная дата «dd.mm[.yyyy]» или «12 мая». Возвращает (дата, остаток)."""
    for m in re.finditer(r"\b(\d{1,2})[.](\d{1,2})(?:[.](\d{2,4}))?\b", rest):
        dd, mm = int(m.group(1)), int(m.group(2))
        if not (1 <= mm <= 12 and 1 <= dd <= 31):
            continue  # может быть время с точкой («18.30»)
        yy = int(m.group(3)) if m.group(3) else now_dt.year
        if yy < 100:
            yy += 2000
        try:
            return datetime(yy, mm, dd), \
                rest[:m.start()] + " " + rest[m.end():]
        except ValueError:
            continue
    low = rest.lower()
    mo = "|".join(MONTHS)
    m = re.search(rf"\b(\d{{1,2}})\s+({mo})[а-яё]*\b", low)
    if m:
        mon = next(v for k, v in MONTHS.items()
                   if m.group(2).startswith(k))
        try:
            return datetime(now_dt.year, mon, int(m.group(1))), \
                rest[:m.start()] + " " + rest[m.end():]
        except ValueError:
            return None, rest
    return None, rest


def parse_event_text(text: str, now: float | None = None) -> ParsedEvent | None:
    """Разбирает фразу в событие. None — если не нашли ни дня, ни повтора."""
    now_dt = datetime.fromtimestamp(now if now is not None else time.time())
    rest = text.strip()

    # Повтор: «каждый понедельник», «ежедневно», «по вторникам».
    repeat: list[int] = []
    if re.search(r"\bкажд|\bежедневно\b|\bпо\s", rest, re.IGNORECASE):
        if re.search(r"ежедневно|каждый\s+день", rest, re.IGNORECASE):
            repeat = list(range(7))
        else:
            repeat = _weekdays_in(rest)
        rest = re.sub(r"\bкажд[а-яё]*\b|\bежедневно\b", " ", rest,
                      flags=re.IGNORECASE)

    # Сначала явная дата («15.12»), иначе regex времени съест её как «15:12».
    day, rest = _extract_date(rest, now_dt)

    hour, minute, rest = _extract_time(rest)

    low = rest.lower()
    if not repeat and day is None:
        for word, offset in DAY_WORDS.items():
            if re.search(rf"\b{word}\b", low):
                day = now_dt + timedelta(days=offset)
                break
        if day is None:
            dows = _weekdays_in(rest)
            if dows:
                # ближайший упомянутый день недели, включая сегодня
                delta = min((d - now_dt.weekday()) % 7 for d in dows)
                day = now_dt + timedelta(days=delta)
        if day is None and hour is not None:
            day = now_dt  # только время — считаем, что «сегодня»

    if repeat:
        day = now_dt  # повтор привязан к дням недели, начало — с сегодня
    if day is None:
        return None

    start = day.replace(hour=hour or 9, minute=minute,
                        second=0, microsecond=0)

    # Заголовок: убираем день/время/маркеры и служебные слова.
    mo = "|".join(MONTHS)
    title = re.sub(
        rf"\b(?:сегодня|завтра|послезавтра|утром|вечером|днём|ночью)\b|"
        rf"\b\d{{1,2}}[.]\d{{1,2}}(?:[.]\d{{2,4}})?\b|"
        rf"\b\d{{1,2}}\s+(?:{mo})[а-яё]*\b",
        " ", rest, flags=re.IGNORECASE)
    title = re.sub(
        r"[а-яёА-ЯЁ]+",
        lambda m: " " if _weekday_of(m.group(0)) is not None
        else m.group(0), title)
    title = re.sub(r"\s+", " ", title).strip(" ,.!—-")
    prev = None
    while prev != title:
        prev = title
        title = re.sub(r"^(?:и|в|во|на|к|по|с)\s+", "", title)
        title = re.sub(r"\s+(?:и|в|во|на|к|по|с)$", "", title)
    if not title:
        title = "Событие"
    return ParsedEvent(title=title[0].upper() + title[1:],
                       start_ts=start.timestamp(), repeat_weekdays=repeat)
