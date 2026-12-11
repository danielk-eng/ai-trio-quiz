"""Сценарные тесты офлайн-движка core/llm.py.

Без CLOUDRU_API_KEY клиент отвечает контекстно-осмысленным движком:
различает рефлексию, тональность, JSON-промпты (викторина, NLU
календаря), суммаризацию и чат от лица персоны.
"""

import asyncio

import pytest
import json

from core.llm import LLMClient, LLMSettings


def run(coro):
    return asyncio.run(coro)


def offline_client():
    return LLMClient(LLMSettings(api_key=None))


PERSONA_SYSTEM = (
    "Ты — Мира, собеседник в приложении-компаньоне.\n"
    "Имя: Мира\n"
    "Биография: живёт в небольшом городе, работает редактором, "
    "любит утренний кофе и длинные прогулки\n"
    "Характер: тёплый, любопытный, немного ироничный\n"
    "Настроение: радостное\n"
    "Сейчас я: листаю записи и пью кофе\n"
    "Отвечай от первого лица, по-русски, в 1-3 предложения."
)


def _chat(client, messages):
    return run(client.chat(messages)).content


# ----------------------------------------------------------------------
# Чат-персонаж: диалог из 5+ реплик
# ----------------------------------------------------------------------

def test_persona_dialogue_varied_and_contextual():
    client = offline_client()
    messages = [{"role": "system", "content": PERSONA_SYSTEM}]
    replicas = [
        "Привет! Меня зовут Аня",
        "Я живу в Казани и люблю джаз",
        "Как дела?",
        "Что ты делаешь?",
        "Понимаешь, у меня сегодня был очень тяжёлый и плохой день",
        "Спасибо за поддержку",
        "Пока, до завтра!",
    ]
    replies = []
    for user_msg in replicas:
        messages.append({"role": "user", "content": user_msg})
        content = _chat(client, messages)
        replies.append(content)
        messages.append({"role": "assistant", "content": content})
    run(client.close())

    assert all(len(r) > 5 for r in replies), "все ответы непустые"
    assert len(set(replies)) == len(replies), "нет дословных повторов"
    joined = "\n".join(replies)
    assert "Аня" in joined, "имя пользователя используется"
    # факт «люблю джаз» отражён в ответах
    assert "джаз" in joined
    # разные интенты → разные типы реакций
    greet, fact, mood, doing, sad, thanks, bye = replies
    assert not greet.rstrip("!?.").endswith("Привет") or "Аня" in greet
    assert "настроение" in mood or "дела" in mood or "?" in mood
    assert "кофе" in doing or "листаю" in doing or "записи" in doing
    assert not sad.startswith("Привет")
    assert "пожалуйста" in thanks.lower() or "не за что" in thanks.lower()
    assert "пока" in bye.lower() or "до " in bye.lower()


def test_persona_uses_memory_facts():
    client = offline_client()
    system = (PERSONA_SYSTEM
              + "\nВоспоминания:\n- Пользователя зовут Петя.\n"
                "- Пользователь любит шахматы.")
    reply = _chat(client, [
        {"role": "system", "content": system},
        {"role": "user", "content": "Привет, я вернулся!"},
    ])
    assert "Петя" in reply
    run(client.close())


def test_persona_replies_are_not_repeated_across_turns():
    client = offline_client()
    messages = [{"role": "system", "content": PERSONA_SYSTEM}]
    seen = set()
    for msg in ("Расскажи что-нибудь", "Интересно, а ещё?",
                "Я сегодня гулял по набережной", "А я люблю кино"):
        messages.append({"role": "user", "content": msg})
        content = _chat(client, messages)
        assert content not in seen
        seen.add(content)
        messages.append({"role": "assistant", "content": content})
    run(client.close())


# ----------------------------------------------------------------------
# JSON-промпты: викторина и NLU календаря
# ----------------------------------------------------------------------

def test_offline_quiz_prompt_returns_valid_schema_json():
    Q = pytest.importorskip("apps.quiz.questions")

    client = offline_client()
    system = (
        "Ты генератор викторин. Составь вопросы по статье Wikipedia. "
        "Ответь строго JSON-массивом объектов {question, answer, "
        "distractors[3], explanation, type, difficulty}."
    )
    user = ('Тема статьи: «Луна». Составь 4 вопроса.\n\n'
            "Луна — естественный спутник Земли и ближайшее к ней "
            "небесное тело. Она образовалась около 4,5 миллиарда лет "
            "назад. Первую мягкую посадку совершил аппарат «Луна-9» "
            "в 1966 году, а 20 июля 1969 года на Луну ступил "
            "Нил Армстронг.")
    resp = run(client.chat([
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]))
    qs = Q.parse_llm_questions(resp.content)
    assert len(qs) >= 1
    for q in qs:
        assert len(q.distractors) == 3
        assert q.answer not in q.distractors
    run(client.close())


def test_offline_event_prompt_returns_schema_json():
    client = offline_client()
    system = (
        "Разбери фразу в событие календаря. Ответь ТОЛЬКО JSON: "
        "{\"title\": str, \"date\": \"YYYY-MM-DD\" или null, "
        "\"time\": \"HH:MM\" или null, \"weekdays\": [0..6] или null}."
    )
    resp = run(client.chat([
        {"role": "system", "content": system},
        {"role": "user", "content": "завтра в 15:00 встреча с Петей"},
    ]))
    d = json.loads(resp.content[resp.content.index("{"):])
    assert d["title"] and "встреча" in d["title"].lower()
    assert d["time"] == "15:00"
    assert d["date"]  # завтра — конкретная дата
    run(client.close())


def test_offline_event_unparseable_returns_null_title():
    client = offline_client()
    system = "Разбери фразу в событие календаря. Ответь ТОЛЬКО JSON {\"title\": ...}."
    resp = run(client.chat([
        {"role": "system", "content": system},
        {"role": "user", "content": "без даты вообще"},
    ]))
    d = json.loads(resp.content)
    assert not d.get("title")
    run(client.close())


# ----------------------------------------------------------------------
# Прочие типы промптов
# ----------------------------------------------------------------------

def test_offline_summary_prompt():
    client = offline_client()
    resp = run(client.chat([
        {"role": "system", "content":
         "Суммируй новость одним абзацем (2-3 предложения) по-русски."},
        {"role": "user", "content":
         "Байкал — глубочайшее озеро мира. Его максимальная глубина "
         "составляет 1642 метра. В озере сосредоточено около 20 процентов "
         "мировых запасов пресной воды."},
    ]))
    assert "Байкал" in resp.content
    assert len(resp.content) < 300
    run(client.close())


def test_offline_sentiment_prompt():
    client = offline_client()
    system = "Оцени эмоциональную тональность текста. Ответь только числом."
    pos = run(client.chat([
        {"role": "system", "content": system},
        {"role": "user", "content": "Отличный день, всё замечательно!"},
    ]))
    neg = run(client.chat([
        {"role": "system", "content": system},
        {"role": "user", "content": "Ужасно, всё очень плохо и грустно."},
    ]))
    assert float(pos.content) > float(neg.content)
    run(client.close())


def test_offline_reflection_prompt():
    client = offline_client()
    resp = run(client.chat([
        {"role": "system", "content":
         "Сделай короткую рефлексию по диалогу — обобщи темы."},
        {"role": "user", "content": "Обожаю горные походы и каякинг."},
        {"role": "assistant", "content": "Горы и вода — классное сочетание."},
        {"role": "user", "content": "Да, в горах каякинг — лучшее."},
    ]))
    assert resp.offline and resp.content
    run(client.close())


def test_offline_unknown_json_prompt_returns_empty_object():
    client = offline_client()
    resp = run(client.chat([
        {"role": "system", "content": "Ответь строго в формате JSON."},
        {"role": "user", "content": "что-то непонятное"},
    ]))
    json.loads(resp.content)  # валидный JSON
    run(client.close())


def test_persona_memory_recall_question():
    """«Что ты помнишь обо мне?» перечисляет факты из воспоминаний."""
    client = offline_client()
    system = (PERSONA_SYSTEM
              + "\nВоспоминания:\n- Пользователя зовут Аня.\n"
                "- Пользователь любит кошек.\n"
                "- Пользователь живёт в Казани.")
    reply = _chat(client, [
        {"role": "system", "content": system},
        {"role": "user", "content": "Что ты помнишь обо мне?"},
    ])
    assert "Аня" in reply and "кошек" in reply and "Казани" in reply
    run(client.close())


def test_persona_tell_about_yourself_uses_bio():
    """«Расскажи о себе» отвечает биографией, а не общей отпиской."""
    client = offline_client()
    reply = _chat(client, [
        {"role": "system", "content": PERSONA_SYSTEM},
        {"role": "user", "content": "Расскажи о себе"},
    ])
    assert "Мира" in reply
    assert "редактор" in reply or "кофе" in reply or "прогул" in reply
    run(client.close())


def test_persona_no_stray_exclamation_after_emoji():
    """«…✨!» — артефакт склейки; после эмодзи восклицания не ставим."""
    client = offline_client()
    for msg in ("привет", "расскажи что-нибудь", "а ещё?", "супер!"):
        reply = _chat(client, [
            {"role": "system", "content": PERSONA_SYSTEM},
            {"role": "user", "content": msg},
        ])
        assert not reply.rstrip().endswith(("✨!", "🙂!", "😊!")), reply
    run(client.close())


def test_persona_no_emoji_on_supportive_reply():
    """На тяжёлое сообщение ответ — поддержка без весёлых эмодзи."""
    client = offline_client()
    reply = _chat(client, [
        {"role": "system", "content": PERSONA_SYSTEM},
        {"role": "user", "content": "мне очень плохо, всё ужасно и грустно"},
    ])
    assert "✨" not in reply and "🙂" not in reply and "😊" not in reply
    assert not reply.rstrip().endswith("!") or reply.count("!") == 0
    run(client.close())
