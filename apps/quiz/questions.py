"""Генерация вопросов викторины: LLM-конвейер и офлайн-шаблоны.

LLM-путь: промпт просит JSON-массив объектов
{question, answer, distractors[3], explanation, type, difficulty};
ответ парсится с валидацией (parse_llm_questions) — битый JSON ведёт к
повторной попытке, затем к офлайн-фолбэку.

Офлайн-путь живёт в ядре (core/quizgen.py): cloze-вопросы по фактам
текста (годы, даты, числа, персоны, географические названия, прочие
сущности) и прямые вопросы по определениям «X — это …»; дистракторы —
однотипные сущности из того же текста или пертурбации чисел/дат.
Публичные имена переэкспортируются здесь для совместимости.
"""

from __future__ import annotations

import json
import re

from core.quizgen import (  # noqa: F401  (переэкспорт для совместимости)
    BOOL_ANSWERS, QUESTION_TYPES, Question, answer_correct,
    generate_offline, normalize_answer, offline_candidates,
    options_for, questions_as_llm_json, select_questions, text_match,
)

__all__ = [
    "BOOL_ANSWERS", "QUESTION_TYPES", "Question", "QuestionParseError",
    "answer_correct", "normalize_answer", "text_match",
    "build_llm_messages", "parse_llm_questions",
    "generate_offline", "offline_candidates", "options_for",
    "select_questions", "questions_as_llm_json",
]


class QuestionParseError(ValueError):
    """Ответ LLM не удалось разобрать в валидный список вопросов."""


# ======================================================================
# LLM-генерация: промпт и парсинг
# ======================================================================

def build_llm_messages(
    title: str,
    text: str,
    count: int,
    difficulty_label: str,
    type_hint: str = "",
    age_note: str = "",
) -> list[dict]:
    """Сообщения для chat(): просим строгий JSON без markdown."""
    types = ", ".join(QUESTION_TYPES)
    hint = f" Предпочтительные типы вопросов: {type_hint}." if type_hint else ""
    audience = f" Аудитория викторины: {age_note}." if age_note else ""
    return [
        {"role": "system", "content": (
            "Ты — генератор вопросов для учебной викторины по тексту "
            "статьи. Отвечай СТРОГО JSON-массивом без markdown-обёрток "
            "и комментариев. Каждый элемент: {\"question\": str, "
            "\"answer\": str, \"distractors\": [str, str, str], "
            "\"explanation\": str, \"type\": один из [" + types + "], "
            "\"difficulty\": 1|2|3}. Требования: вопросы только по "
            "содержанию текста; answer — короткий точный ответ; "
            "дистракторы правдоподобные, но неверные и не совпадающие "
            "с ответом; explanation — одно предложение из текста. "
            "Особые типы: «верно/неверно» — утверждение, answer строго "
            "«Верно» или «Неверно», distractors пустой; «текст» — "
            "вопрос со свободным вводом ответа, distractors пустой.")},
        {"role": "user", "content": (
            f"Тема статьи: «{title}». Составь {count} {difficulty_label} "
            f"вопросов по тексту ниже.{hint}{audience}\n\n{text}")},
    ]


def parse_llm_questions(raw: str) -> list[Question]:
    """Разбирает ответ LLM в список Question.

    Терпим к ```json-обёрткам и прозе вокруг массива; невалидные
    элементы пропускаются. Если ни одного вопроса — QuestionParseError.
    """
    data = _extract_json(raw)
    if data is None:
        raise QuestionParseError("в ответе нет JSON-массива")
    if isinstance(data, dict):
        for key in ("questions", "items", "data"):
            if isinstance(data.get(key), list):
                data = data[key]
                break
    if not isinstance(data, list):
        raise QuestionParseError("JSON не является массивом")
    questions = [q for q in (_clean_item(it) for it in data) if q]
    if not questions:
        raise QuestionParseError("ни один элемент не прошёл валидацию")
    return questions


def _extract_json(raw: str):
    text = raw.strip()
    text = re.sub(r"^```(?:json|JSON)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        pass
    m = re.search(r"\[.*\]", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except (json.JSONDecodeError, ValueError):
            pass
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if m:
        try:
            return json.loads(m.group(0))
        except (json.JSONDecodeError, ValueError):
            pass
    return None


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


_TYPE_ALIASES = {
    "верно/неверно": "верно/неверно", "правда/ложь": "верно/неверно",
    "истина/ложь": "верно/неверно", "bool": "верно/неверно",
    "boolean": "верно/неверно", "tf": "верно/неверно",
    "текст": "текст", "ввод": "текст", "ввод текста": "текст",
    "text": "текст", "open": "текст", "open-ended": "текст",
}


def _clean_item(it) -> Question | None:
    if not isinstance(it, dict):
        return None
    question = str(it.get("question") or "").strip()
    answer = str(it.get("answer") or "").strip()
    if not (5 <= len(question) <= 400) or not (1 <= len(answer) <= 120):
        return None
    raw_d = it.get("distractors") or it.get("options") or []
    if not isinstance(raw_d, list):
        return None
    distractors, seen = [], {_norm(answer)}
    for d in raw_d:
        d = str(d).strip()
        if not d or len(d) > 120 or _norm(d) in seen:
            continue
        seen.add(_norm(d))
        distractors.append(d)
    qtype = str(it.get("type") or it.get("qtype") or "факт").lower()
    qtype = _TYPE_ALIASES.get(qtype, qtype)
    if qtype not in QUESTION_TYPES:
        qtype = "факт"
    if qtype == "верно/неверно":
        # Приводим ответ к «Верно»/«Неверно» и фиксируем опции.
        neg = {"неверно", "нет", "ложь", "false", "no"}
        answer = "Неверно" if _norm(answer) in neg else "Верно"
        distractors = ["Неверно" if answer == "Верно" else "Верно"]
    elif qtype != "текст" and len(distractors) < 2:
        return None
    try:
        difficulty = int(it.get("difficulty", 2))
    except (TypeError, ValueError):
        difficulty = 2
    return Question(
        question=question, answer=answer, distractors=distractors[:3],
        explanation=str(it.get("explanation") or "")[:400],
        qtype=qtype, difficulty=max(1, min(3, difficulty)))
